"""Split code-switched text into tokens.

The rules are kept simple so that every stage tokenizes text the same way:

1. Split on whitespace.
2. Inside each piece, a run of Chinese characters is split into words with
   jieba, or into single characters if jieba is not installed.
3. Letters and digits of other scripts (English, Korean, ...) stay together,
   so an English word with a Korean particle such as "deadline이라서" is one
   token (its language tag is ``mixed``). Apostrophes and hyphens inside a
   word ("don't", "check-in") and dots or commas inside a number ("3.5",
   "1,000") are kept.
4. Korean letters written on their own (ㅋㅋㅋ, ㅠㅠ) form their own token.
5. Every other character is a token of its own, except that a repeated mark
   such as "!!!" or "……" stays together. Emoji keep their modifiers.

Example (with jieba installed)::

    >>> tokenize("我今天meeting太多了!!")
    ['我', '今天', 'meeting', '太多', '了', '!!']

Data preparation stores the tokens in each record (the ``tokens`` field), so
later stages should use the stored tokens instead of tokenizing again.

Human and AI texts must be tokenized with the same jieba version, because
word counts and n-gram features depend on the segmentation.
"""

from __future__ import annotations

import unicodedata
import warnings

from csdetect.codeswitch import char_script

WORD_JOINERS = ("'", "’", "-")   # don't, don’t, check-in
NUMBER_JOINERS = (".", ",")           # 3.5, 1,000
ZWJ = "‍"                        # zero-width joiner inside emoji sequences

_jieba = None  # the jieba module once loaded, False if it is not installed


def tokenize(text: str, use_jieba: bool = True) -> list[str]:
    """Return the tokens of ``text`` (see the module docstring for the rules)."""
    tokens = []
    for chunk in text.split():
        units = _units(chunk)
        i = 0
        while i < len(units):
            kind = _kind(units[i])
            j = i + 1
            if kind == "word":
                while j < len(units):
                    if _kind(units[j]) == "word":
                        j += 1
                    elif (
                        j + 1 < len(units)
                        and _kind(units[j + 1]) == "word"
                        and _joins(units[j - 1], units[j], units[j + 1])
                    ):
                        j += 2
                    else:
                        break
                tokens.append("".join(units[i:j]))
            elif kind in ("han", "jamo"):
                while j < len(units) and _kind(units[j]) == kind:
                    j += 1
                if kind == "han":
                    tokens.extend(_split_han(units[i:j], use_jieba))
                else:
                    tokens.append("".join(units[i:j]))
            else:
                while j < len(units) and units[j] == units[i]:
                    j += 1
                tokens.append("".join(units[i:j]))
            i = j
    return tokens


def _units(chunk: str) -> list[str]:
    """Split a chunk into characters, keeping combining marks, emoji modifiers
    and zero-width-joiner sequences attached to the character before them."""
    units: list[str] = []
    for ch in chunk:
        if units and (_is_modifier(ch) or units[-1].endswith(ZWJ)):
            units[-1] += ch
        else:
            units.append(ch)
    return units


def _is_modifier(ch: str) -> bool:
    return (
        unicodedata.category(ch).startswith("M")  # combining marks, variation selectors
        or ch == ZWJ
        or 0x1F3FB <= ord(ch) <= 0x1F3FF          # emoji skin tones
    )


def _kind(unit: str) -> str:
    ch = unit[0]
    if char_script(ch) == "han":
        return "han"
    if 0x3130 <= ord(ch) <= 0x318F:               # Hangul letters on their own: ㅋ, ㅠ
        return "jamo"
    if ch.isalnum():
        return "word"
    return "mark"


def _joins(before: str, mid: str, after: str) -> bool:
    """Whether ``mid`` stays inside the word between ``before`` and ``after``."""
    if mid in WORD_JOINERS:
        return True
    return mid in NUMBER_JOINERS and before[0].isdigit() and after[0].isdigit()


def _split_han(units: list[str], use_jieba: bool) -> list[str]:
    if use_jieba and _load_jieba():
        return [w for w in _jieba.lcut("".join(units)) if w.strip()]
    return list(units)


def _load_jieba() -> bool:
    global _jieba
    if _jieba is None:
        try:
            import jieba
        except ImportError:
            warnings.warn(
                "jieba is not installed, so Chinese is split into single characters "
                "(pip install jieba)"
            )
            _jieba = False
        else:
            jieba.setLogLevel(60)  # hide the "Building prefix dict" messages
            _jieba = jieba
    return bool(_jieba)
