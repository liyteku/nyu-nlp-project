"""Text cleaning shared by human and AI texts (owner: Lewis).

The human posts are years old and come from Weibo, Reddit or news sites;
the AI texts are written today by a model. Left alone, a detector could
tell them apart by format (emoticon codes, repost chains, spacing) without
learning anything about who wrote the text. So every text, human or AI,
goes through the same ``normalize`` before any detector sees it
(docs/research_plan.md, section 10).

A record stores both versions: ``text`` is the normalized text that all
main results use, and ``text_raw`` is the text as published with only user
names and links replaced (``anonymize``).
"""

from __future__ import annotations

import re

URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@[\w\-]+")


def anonymize(text: str) -> str:
    """Replace links with HTTPURL and user mentions with @USER (as BERTweet does)."""
    return MENTION.sub("@USER", URL.sub("HTTPURL", text))


def normalize(text: str, lowercase: bool = False) -> str:
    """Return the cleaned text that detectors see. Still to write.

    Planned steps, applied in this order to every text:

    1. Remove links and @mentions.
    2. Weibo: cut the repost chain (everything from the first "//@"), and
       remove "[...]" emoticon codes and "回复@name:" prefixes.
    3. Remove the "#" marks of hashtags but keep their words.
    4. Remove emoji and other pictographs.
    5. Turn line breaks and runs of spaces into one space; strip the ends.
    6. Shorten a character repeated more than three times to three
       ("哈哈哈哈哈" -> "哈哈哈", "ㅋㅋㅋㅋㅋ" -> "ㅋㅋㅋ", "!!!!!" -> "!!!").
    7. With ``lowercase=True`` (Block B only, because the Calvillo sentences
       are lower-cased), lower-case Latin letters.

    The function must be idempotent: normalize(normalize(x)) == normalize(x),
    so the checker can verify that a stored ``text`` is already normalized.

    To decide after the first shortcut probes: whether to unify full-width
    and half-width punctuation.
    """
    raise NotImplementedError
