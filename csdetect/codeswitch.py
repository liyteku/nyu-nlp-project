"""Shared helpers for scripts, language tags and switch points.

Language tags come from a fixed rule on writing systems (``script_tag``):

    Chinese characters           -> "zh"
    Hangul                       -> "ko"
    Latin letters                -> "en"
    Latin letters plus either    -> "mixed"   (e.g. "deadline이라서")
    anything else                -> "other"   (punctuation, digits, emoji)

The rule is deterministic and reads nothing but the token. It is not
trained, and it has nothing to do with the human/AI answer key (the
``provenance`` field of a record).

Known limits: the rule treats every Latin-letter word as English, including
names (Taipei), acronyms (KTV) and romanized Chinese or Korean (jiayou). We
measure its accuracy by hand on a small sample (docs/annotation_guidelines.md,
task 3). Levi: extra rules (for example for acronyms) go here, and each
change must be re-checked against that sample.
"""

from __future__ import annotations

from typing import Sequence

TAGS = ("zh", "ko", "en", "mixed", "other")
LANGUAGE_TAGS = ("zh", "ko", "en", "mixed")


def char_script(ch: str) -> str:
    """Return the script of one character: han, hangul, latin, digit or other."""
    code = ord(ch)
    if (
        0x4E00 <= code <= 0x9FFF        # CJK Unified Ideographs
        or 0x3400 <= code <= 0x4DBF     # Extension A
        or 0xF900 <= code <= 0xFAFF     # Compatibility Ideographs
        or 0x20000 <= code <= 0x2FA1F   # Extensions B and later
    ):
        return "han"
    if (
        0xAC00 <= code <= 0xD7A3        # Hangul syllables
        or 0x1100 <= code <= 0x11FF     # Hangul Jamo
        or 0x3130 <= code <= 0x318F     # Hangul Compatibility Jamo
    ):
        return "hangul"
    if ch.isdigit():
        return "digit"
    if (
        ("a" <= ch <= "z")
        or ("A" <= ch <= "Z")
        or (0x00C0 <= code <= 0x024F and ch.isalpha())  # exclude × and ÷
        or 0xFF21 <= code <= 0xFF3A     # full-width A-Z
        or 0xFF41 <= code <= 0xFF5A     # full-width a-z
    ):
        return "latin"
    return "other"


def token_scripts(token: str) -> set[str]:
    """Return the set of letter scripts (han, hangul, latin) used in a token."""
    return {char_script(ch) for ch in token} & {"han", "hangul", "latin"}


def script_tag(token: str) -> str:
    """Language tag of one token, from its script alone (see the module docstring)."""
    scripts = token_scripts(token)
    if not scripts:
        return "other"
    if "latin" in scripts:
        return "en" if scripts == {"latin"} else "mixed"
    return "ko" if "hangul" in scripts else "zh"


def script_tags(tokens: Sequence[str]) -> list[str]:
    """Language tag of every token."""
    return [script_tag(token) for token in tokens]


def switch_points(tags: Sequence[str]) -> list[int]:
    """Return the indices of tokens where the language changes.

    * A zh, ko or en token is a switch point when the last language token
      before it was on the other side (English vs. Chinese or Korean).
    * A mixed token (an English word with a Korean ending, such as
      "deadline이라서") always counts as one switch point. It ends in Korean,
      so an English token right after it is another switch point.
    * other tokens are skipped: they neither switch nor reset the language.

    Example: [zh, zh, en, other, zh] -> [2, 4]
             [ko, mixed, ko]         -> [1]
    """
    points = []
    current = None  # "en" or "native" (Chinese or Korean)
    for i, tag in enumerate(tags):
        if tag == "mixed":
            points.append(i)
            current = "native"
        elif tag in ("zh", "ko", "en"):
            side = "en" if tag == "en" else "native"
            if current is not None and side != current:
                points.append(i)
            current = side
    return points


def switch_rate(tags: Sequence[str]) -> float:
    """Share of language tokens (zh, ko, en, mixed) that are switch points.

    Returns 0.0 for a text with no language tokens.
    """
    n_language = sum(1 for tag in tags if tag in LANGUAGE_TAGS)
    if n_language == 0:
        return 0.0
    return len(switch_points(tags)) / n_language


def has_switch(tags: Sequence[str]) -> bool:
    """True if the text switches language at least once.

    Used to reject AI outputs that were asked to code-switch but stayed in
    one language (docs/research_plan.md, section 6).
    """
    return bool(switch_points(tags))
