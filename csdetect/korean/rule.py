"""The code-switching level rule for Korean and the Block C filters (docs/korean_plan.md).

The Chinese level rule (``csdetect.data.candidates``, version v4) is frozen, so it is not
changed; this module wraps it for Korean. Two things differ:

1. **English words with a Korean ending.** Korean attaches particles and endings to an
   English word in the same token: ``deadline이라서``, ``meeting은``. The Chinese rule sees
   one mixed token and does not count it. Here such a token is split into its Latin part
   and its Hangul ending; the Latin part goes through the same English-word test, in
   context, and if it counts, the token counts. The research plan (section 5.4) puts a
   post with such a token at **level 2**, since the ending makes the English word part of
   the Korean grammar.
2. **A Korean stoplist.** Korean comments name broadcasters, agencies, idol groups and
   platforms in Latin letters (sbs, jyp, bts, ost, sns), mostly in lower case, so the
   Chinese rule's "all capitals is an acronym" test does not catch them. They are names,
   not code-switching.

The level is a property of the text (like a language tag), never the provenance.
"""

from __future__ import annotations

import re
from typing import Sequence

from csdetect.codeswitch import char_script, script_tags
from csdetect.data.candidates import english_word_indices
from csdetect.data.normalize import anonymize, normalize
from csdetect.data.tokenizer import tokenize

RULE_VERSION = "ko1"

# A Latin word followed directly by Hangul in one token: deadline이라서, check-in했어.
MIXED = re.compile(r"^([A-Za-z]+(?:['’\-][A-Za-z]+)*)([가-힣]+)$")

# Names written in Latin letters in Korean comments that are not code-switching.
KO_STOPLIST = frozenset({
    # broadcasters and channels
    "kbs", "mbc", "sbs", "jtbc", "tvn", "ocn", "mnet", "ebs", "ytn", "mbn", "tv", "kbs2",
    # agencies and idol groups
    "jyp", "yg", "sm", "hybe", "bts", "exo", "twice", "bigbang", "blackpink", "shinee", "got",
    "iu", "wanna", "seventeen", "monsta", "mamamoo", "apink", "aoa", "gfriend", "redvelvet",
    "winner", "ikon", "nct", "wjsn", "izone", "itzy", "ive", "aespa", "gd",
    # platforms and services
    "sns", "naver", "daum", "kakao", "youtube", "netflix", "instagram", "insta", "facebook",
    "twitter", "melon", "genie", "vlive", "afreeca", "dc", "pc", "pd", "ceo", "cf", "mv",
    "ost", "cg", "dvd", "imax", "cgv", "lol", "nba", "mlb", "kbo",
    # laughter and chat shorthand in Latin letters
    "kkk", "kk", "zz", "zzz", "lol", "omg", "wtf",
})

MIN_HANGUL = 4       # at least 4 Hangul syllables
MIN_CHARS = 15       # normalized length limits, as for Block A
MAX_CHARS = 200
MOSTLY_ENGLISH_RATIO = 2.0


def split_mixed(token: str) -> tuple[str, str] | None:
    """(Latin part, Hangul ending) of a token such as "deadline이라서", else None."""
    match = MIXED.match(token)
    return (match.group(1), match.group(2)) if match else None


def english_indices_ko(tokens: Sequence[str]) -> tuple[list[int], list[int]]:
    """Indices of the tokens that count as English words, and the subset of those that are
    English words with a Korean ending.

    Mixed tokens are replaced by their Latin part before the Chinese rule's English-word
    test runs, so its context rules (names, titles, quotations) still apply to them.
    """
    latin_view, attached = [], set()
    for i, token in enumerate(tokens):
        parts = split_mixed(token)
        if parts:
            latin_view.append(parts[0])
            attached.add(i)
        else:
            latin_view.append(token)
    indices = [i for i in english_word_indices(latin_view) if _base(latin_view[i]) not in KO_STOPLIST]
    return indices, [i for i in indices if i in attached]


def cs_level_ko(tokens: Sequence[str]) -> int:
    """Level 0, 1 or 2 (research plan, section 5.4).

    0: no English word. 2: an English word with a Korean ending, two adjacent English
    words (a phrase), or three or more English words. 1: otherwise (single inserted words).
    """
    indices, attached = english_indices_ko(tokens)
    if not indices:
        return 0
    if attached or len(indices) >= 3 or any(b - a == 1 for a, b in zip(indices, indices[1:])):
        return 2
    return 1


def is_mostly_english_ko(tokens: Sequence[str], ratio: float = MOSTLY_ENGLISH_RATIO) -> bool:
    """True if Latin-letter tokens outnumber Korean tokens by more than ``ratio`` to 1."""
    tags = script_tags(tokens)
    return sum(t == "en" for t in tags) > ratio * sum(t in ("ko", "mixed") for t in tags)


def count_script(text: str, script: str) -> int:
    return sum(1 for ch in text if char_script(ch) == script)


def has_latin(text: str) -> bool:
    return any(char_script(ch) == "latin" for ch in text)


def prepare_post(post: dict) -> dict:
    """A copy of a loaded post with its normalized text, tokens, language tags, Korean rule
    level and the reasons it cannot enter Block C (``block_c_reasons``).

    The Chinese ``normalize`` is used as is: its Weibo- and Chinese-specific steps do not
    fire on Korean text, and its general steps (links, mentions, emoji, repeated characters
    such as ㅋㅋㅋㅋㅋ -> ㅋㅋㅋ, final punctuation) apply to Korean human and AI text alike.
    """
    text = normalize(post["raw"])
    tokens = tokenize(text, use_jieba=False)
    prepared = dict(post)
    prepared.update(
        text=text,
        tokens=tokens,
        lang_tags=script_tags(tokens),
        n_chars=len(text),
        n_hangul=count_script(text, "hangul"),
        n_han=count_script(text, "han"),
        has_latin=has_latin(text),
        level=cs_level_ko(tokens),
        mostly_english=is_mostly_english_ko(tokens),
    )
    prepared["reasons"] = block_c_reasons(prepared)
    return prepared


def block_c_reasons(prepared: dict) -> list[str]:
    """Every reason why a prepared post cannot enter Block C (empty list = it can).

    "empty", "few_korean" (under 4 Hangul syllables), "length" (outside 15-200
    characters), "mostly_english", "hanja" (Chinese characters: an AI text in Korean is
    rejected for them too, so the human side may not have them either), "list" (a
    numbered chart or ranking, e.g. a song list), "placeholder" (a platform's notice in place
    of a removed comment, such as Naver's 클린봇 message: 7,984 in BEEP!, written by no one).
    """
    text = prepared["text"]
    if not text:
        return ["empty"]
    reasons = []
    if prepared["n_hangul"] < MIN_HANGUL:
        reasons.append("few_korean")
    if not MIN_CHARS <= prepared["n_chars"] <= MAX_CHARS:
        reasons.append("length")
    if prepared["mostly_english"]:
        reasons.append("mostly_english")
    if prepared["n_han"]:
        reasons.append("hanja")
    if NUMBERED.search(text):
        reasons.append("list")
    if PLACEHOLDER.search(text):
        reasons.append("placeholder")
    return reasons


PLACEHOLDER = re.compile(r"^클린봇이 부적절한 표현을 감지한 댓글입니다\.?$")
NUMBERED = re.compile(r"(?:^|\s)1[.)]?\s*\S+.*?\s2[.)]\s*\S+.*?\s3[.)]\s*\S", re.DOTALL)


def make_human_record(post: dict, condition: str, cs_level: int | None = None) -> dict:
    """An original human Block C record in the shared format (docs/data_format.md)."""
    record = {
        "id": post["id"], "group_id": post["id"], "block": "C", "pair": post["pair"],
        "source": post["source"], "provenance": "human", "condition": condition,
        "version": "original", "date": post["date"], "text": post["text"],
    }
    if cs_level is not None:
        record["cs_level"] = cs_level
    record["text_raw"] = anonymize(post["raw"])
    record["tokens"] = post["tokens"]
    record["lang_tags"] = post["lang_tags"]
    return record


def _base(token: str) -> str:
    token = token.lower()
    return token[:-2] if token.endswith(("'s", "’s")) else token
