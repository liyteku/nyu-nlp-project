"""Find posts that might be code-switched, with a fixed rule (owner: Lewis).

This is the rule behind the candidate counts in docs/data_sources.md, so
change it only together with those counts. It only proposes candidates:
whether a post really code-switches is decided by hand
(docs/annotation_guidelines.md, task 1).

After links and @mentions are removed, a post is

* a "B" candidate if it has at least 4 Chinese characters (Hangul syllables
  for Korean) and at least one Latin-letter word of 3 or more letters that
  is not all capitals;
* a "C" candidate (stricter: more likely to switch whole phrases) if it has
  at least 4 Chinese characters (Hangul syllables) and at least 3
  Latin-letter words of 2 or more letters.

Still to add before manual screening (Lewis): drop candidates whose Latin
words all follow "@" or "#", or are not in a list of common English words.
"""

from __future__ import annotations

import re

from csdetect.data.normalize import MENTION, URL

NATIVE = {
    "zh-en": re.compile(r"[一-鿿㐀-䶿]"),  # Chinese characters
    "ko-en": re.compile(r"[가-힣]"),               # Hangul syllables
}
LATIN_WORD = re.compile(r"[A-Za-z]{2,}")
MIN_NATIVE_CHARS = 4


def is_candidate(text: str, pair: str, strict: bool = False) -> bool:
    """True if ``text`` is a "B" candidate, or a "C" candidate with ``strict=True``."""
    text = MENTION.sub(" ", URL.sub(" ", text))
    if len(NATIVE[pair].findall(text)) < MIN_NATIVE_CHARS:
        return False
    words = LATIN_WORD.findall(text)
    if strict:
        return len(words) >= 3
    return any(len(word) >= 3 and not word.isupper() for word in words)
