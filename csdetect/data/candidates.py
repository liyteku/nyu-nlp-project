"""Find code-switched posts with fixed rules (owner: Lewis).

Two rules live here.

**The candidate rule** (``is_candidate``) is the coarse filter behind the
candidate counts in docs/data_sources.md, so change it only together with
those counts. After links and @mentions are removed, a post is

* a "B" candidate if it has at least 4 Chinese characters (Hangul syllables
  for Korean) and at least one Latin-letter word of 3 or more letters that
  is not all capitals;
* a "C" candidate (stricter: more likely to switch whole phrases) if it has
  at least 4 Chinese characters (Hangul syllables) and at least 3
  Latin-letter words of 2 or more letters.

**The level rule** (``cs_level``) decides which posts enter the data as
code-switched (checked against independent judges by scripts/screening.py). It reads the tokens of the
*normalized* text. A token counts as an English word when

1. it has letters only (apostrophes and hyphens are allowed inside), at
   least 2 of them, and is not all capitals (except "OK");
2. its lower-cased form (without a possessive "'s") is among the 15,000
   most frequent English words of wordfreq; a two-letter word must be
   among the 2,000 most frequent and a three-letter word among the 10,000
   most frequent, since rarer short strings are mostly abbreviations (aa,
   pp, isp, dlc) and rarer longer ones mostly names (spacex, sputnik); a
   hyphenated word counts if every part is among the 50,000 most frequent;
3. it is not on the stoplist of names, places, brands, acronyms, laughter
   and romanized Chinese (``csdetect.data.stoplist``), and not a word that
   a dictionary lists only as a proper noun (``proper_only``: Webster's
   Second International, via the english-words package);
4. it is not part of a name, a title or a quotation:
   * two or more capitalized Latin tokens in a row (joined, perhaps, by
     "of", "the", "and", "for", "de", ...) form a name ("Range Rover",
     "Fifty Shades of Grey"), unless every capitalized word is among the
     2,000 most frequent English words ("Happy New Year"); in written
     Chinese, capitals mark names far more often than ordinary words;
   * a single capitalized word inside a sentence counts only if it is
     among the 2,000 most frequent English words ("好Happy", but not
     "坑爹的Nick" or "AOC转的Bernie"); at the start of a sentence any word
     of rule 2 counts;
   * a word such as "river", "island" or "hotel" right after a name is
     part of the name ("singapore river");
   * English inside title marks (《》, ＜＞) is a title, and three or more
     English words inside quotation marks are a quotation (lyrics, a
     slogan), as the annotation guidelines say;
5. it is not part of a multi-word name on the stoplist ("united states"),
   not "am"/"pm" after a number, and not the "up" of the Chinese word
   "up主" (uploader).

The level is 0 with no English word; 2 if two English words are adjacent
tokens (a phrase) or there are 3 or more English words; 1 otherwise. A
post is "mostly English" when its Latin-letter tokens outnumber its
Chinese words by more than ``MOSTLY_ENGLISH_RATIO`` to 1.

The level is a property of the text, like a language tag. It is never the
provenance (human or AI), which comes only from where a text came from.
The rule was tuned against independent judgments of sampled posts (the
screening loop in docs/annotation_guidelines.md, task 1).
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Sequence

from csdetect.codeswitch import script_tag
from csdetect.data.normalize import MENTION, URL
from csdetect.data.stoplist import COMMON_PROPER, MULTIWORD_NAMES, STOPLIST

# The level rule was tuned in three screening rounds and frozen on 26 November
# 2026 (docs/annotation_guidelines.md, task 1). Do not change it any more.
RULE_VERSION = "v4"

NATIVE = {
    "zh-en": re.compile(r"[\U00004E00-\U00009FFF\U00003400-\U00004DBF]"),  # Chinese characters
    "ko-en": re.compile(r"[\U0000AC00-\U0000D7A3]"),                       # Hangul syllables
}
LATIN_WORD = re.compile(r"[A-Za-z]{2,}")
MIN_NATIVE_CHARS = 4

ENGLISH_VOCABULARY_SIZE = 50_000
SHORT_WORD_MAX_RANK = {2: 2_000, 3: 10_000}
LOWERCASE_MAX_RANK = 15_000            # a rarer single lower-case word is mostly a name (spacex, sputnik)
NAME_RUN_MAX_RANK = 2_000
MID_SENTENCE_CAPITAL_MAX_RANK = 2_000
ENGLISH_TOKEN = re.compile(r"[A-Za-z]+(?:['\U00002019\-][A-Za-z]+)*")  # don't, check-in
LATIN_TOKEN = re.compile(r"[A-Za-z]+(?:['\U00002019\-.][A-Za-z]+)*")
NAME_CONNECTORS = {"of", "the", "and", "for", "de", "des", "du", "la", "le", "von", "van", "&", "y"}
SENTENCE_START_AFTER = set("。！？!?.…:：;；“\"「『（(【[~～")
TIME_MARKERS = {"am", "pm"}
CHINESE_COMPOUND_HEADS = {"up": "主"}  # Latin letters that begin a Chinese word: up主
# Words that, right after a name, are part of it: "singapore river", "ellis island".
NAME_SUFFIXES = {
    "river", "county", "island", "islands", "beach", "street", "st", "road", "rd", "avenue", "ave",
    "park", "bay", "lake", "mountain", "mountains", "valley", "square", "station", "airport",
    "university", "college", "hotel", "resort", "mall", "center", "centre", "plaza", "tower",
    "bridge", "village", "town", "city", "studio", "studios", "cafe", "restaurant", "bar", "club",
}
# Title marks: English inside them is a title. Quotes: three or more English
# words inside them are a quotation (lyrics, a slogan), not the writer's own words.
TITLE_MARKS = (("《", "》"), ("＜", "＞"), ("<", ">"), ("〈", "〉"))
QUOTE_MARKS = (("“", "”"), ('"', '"'), ("「", "」"), ("『", "』"))
MIN_QUOTED_WORDS = 3
MOSTLY_ENGLISH_RATIO = 2.0


def is_candidate(text: str, pair: str, strict: bool = False) -> bool:
    """True if ``text`` is a "B" candidate, or a "C" candidate with ``strict=True``."""
    text = MENTION.sub(" ", URL.sub(" ", text))
    if len(NATIVE[pair].findall(text)) < MIN_NATIVE_CHARS:
        return False
    words = LATIN_WORD.findall(text)
    if strict:
        return len(words) >= 3
    return any(len(word) >= 3 and not word.isupper() for word in words)


@lru_cache(maxsize=1)
def english_ranks() -> dict[str, int]:
    """Rank (1 = most frequent) of the 50,000 most frequent English words of wordfreq."""
    from wordfreq import top_n_list

    return {word: rank for rank, word in enumerate(top_n_list("en", ENGLISH_VOCABULARY_SIZE), start=1)}


@lru_cache(maxsize=1)
def proper_only() -> frozenset[str]:
    """Words that Webster's Second International lists only with a capital
    (proper nouns such as edwin, stewart, floyd), lower-cased, minus the
    common proper words we count as English (``COMMON_PROPER``)."""
    from english_words import get_english_words_set

    words = get_english_words_set(["web2"], lower=False, alpha=True)
    lower = {w for w in words if w.islower()}
    capital = {w.lower() for w in words if w[:1].isupper()}

    def inflection_of_lower(word: str) -> bool:  # "kids", "miles", "revised": web2 lists only base forms
        stems = []
        if word.endswith("ies"):
            stems.append(word[:-3] + "y")
        if word.endswith("es"):
            stems.append(word[:-2])
        if word.endswith("s"):
            stems.append(word[:-1])
        if word.endswith("ed"):
            stems += [word[:-2], word[:-1]]
        if word.endswith("ing"):
            stems += [word[:-3], word[:-3] + "e"]
        return any(len(stem) > 1 and stem in lower for stem in stems)

    return frozenset(w for w in capital - lower - COMMON_PROPER if not inflection_of_lower(w))


def _base(token: str) -> str:
    base = token.lower().replace("\U00002019", "'")
    return base[:-2] if base.endswith("'s") else base


def _rank(base: str) -> int | None:
    return english_ranks().get(base)


def is_english_word(token: str) -> bool:
    """Rules 1-3 for one token, without its context."""
    if not ENGLISH_TOKEN.fullmatch(token):
        return False
    letters = sum(ch.isalpha() for ch in token)
    if letters < 2 or (token.isupper() and token != "OK"):
        return False
    base = _base(token)
    if base in STOPLIST or base in proper_only():
        return False
    rank = _rank(base)
    if rank is not None:
        return rank <= SHORT_WORD_MAX_RANK.get(len(base), LOWERCASE_MAX_RANK)
    parts = [part for part in base.split("-") if part]
    return len(parts) > 1 and all(
        _rank(part) is not None and part not in STOPLIST and part not in proper_only() for part in parts
    )


def _capitalized(token: str) -> bool:
    """Has a capital letter but is not all capitals: "Happy", "iPhone", "McQueen"."""
    return any(ch.isupper() for ch in token) and not token.isupper()


def _name_like(token: str) -> bool:
    """A Latin token that can be part of a written name: capitalized or all capitals."""
    return bool(LATIN_TOKEN.fullmatch(token)) and any(ch.isupper() for ch in token)


def _sentence_start(tokens: Sequence[str], i: int) -> bool:
    return i == 0 or tokens[i - 1][-1:] in SENTENCE_START_AFTER


def _spans(tokens: Sequence[str], left: str, right: str) -> list[tuple[int, int]]:
    """(start, end) token ranges strictly inside a pair of marks; an
    unclosed mark is ignored. The same character may open and close (")."""
    spans, open_at = [], None
    for i, token in enumerate(tokens):
        if open_at is None and left in token:
            open_at = i
        elif open_at is not None and right in token:
            spans.append((open_at + 1, i))
            open_at = None
    return spans


def english_word_indices(tokens: Sequence[str]) -> list[int]:
    """Indices of the tokens that count as English words, in context (rules 1-5)."""
    n = len(tokens)
    flags = [is_english_word(token) for token in tokens]
    lowered = [_base(token) for token in tokens]

    # Rule 4: capitals.
    i = 0
    while i < n:
        if not _name_like(tokens[i]):
            i += 1
            continue
        members, k = [i], i + 1
        while k < n:
            if _name_like(tokens[k]):
                members.append(k)
                k += 1
            elif lowered[k] in NAME_CONNECTORS and k + 1 < n and _name_like(tokens[k + 1]):
                members.extend([k, k + 1])
                k += 2
            else:
                break
        named = [m for m in members if _name_like(tokens[m])]
        if len(named) >= 2:
            common = all(
                tokens[m].isupper() and tokens[m] == "OK"
                or (_rank(lowered[m]) or 10**9) <= NAME_RUN_MAX_RANK and lowered[m] not in proper_only()
                for m in named
            )
            if not common:
                for m in members:
                    flags[m] = False
        else:
            m = members[0]
            if flags[m] and _capitalized(tokens[m]) and not _sentence_start(tokens, m):
                flags[m] = (_rank(lowered[m]) or 10**9) <= MID_SENTENCE_CAPITAL_MAX_RANK
        i = k

    # Rule 4, continued: words that end a name ("singapore river").
    for j in range(1, n):
        if flags[j] and lowered[j] in NAME_SUFFIXES and LATIN_TOKEN.fullmatch(tokens[j - 1]) and not flags[j - 1]:
            flags[j] = False

    # Rule 4, continued: titles and quotations.
    for left, right in TITLE_MARKS:
        for start, end in _spans(tokens, left, right):
            flags[start:end] = [False] * (end - start)
    for left, right in QUOTE_MARKS:
        for start, end in _spans(tokens, left, right):
            if sum(flags[start:end]) >= MIN_QUOTED_WORDS:
                flags[start:end] = [False] * (end - start)

    # Rule 5: multi-word names and times.
    for name in MULTIWORD_NAMES:
        width = len(name)
        for j in range(n - width + 1):
            if tuple(lowered[j:j + width]) == name:
                flags[j:j + width] = [False] * width
    for j in range(1, n):
        if flags[j] and lowered[j] in TIME_MARKERS and tokens[j - 1][:1].isdigit():
            flags[j] = False
    for j in range(n - 1):  # "up主" (uploader) is a Chinese internet word
        if flags[j] and lowered[j] in CHINESE_COMPOUND_HEADS and tokens[j + 1][:1] in CHINESE_COMPOUND_HEADS[lowered[j]]:
            flags[j] = False
    return [j for j, flag in enumerate(flags) if flag]


def cs_level(tokens: Sequence[str]) -> int:
    """Code-switching level of a normalized, tokenized text: 0, 1 or 2."""
    indices = english_word_indices(tokens)
    if not indices:
        return 0
    if len(indices) >= 3 or any(b - a == 1 for a, b in zip(indices, indices[1:])):
        return 2
    return 1


def is_mostly_english(tokens: Sequence[str], ratio: float = MOSTLY_ENGLISH_RATIO) -> bool:
    """True if Latin-letter tokens outnumber Chinese words by more than ``ratio`` to 1."""
    tags = [script_tag(token) for token in tokens]
    n_latin = sum(1 for tag in tags if tag == "en")
    n_chinese = sum(1 for tag in tags if tag == "zh")
    return n_latin > ratio * n_chinese
