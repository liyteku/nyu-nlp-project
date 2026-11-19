"""Read each human-written source into simple post dicts (owner: Lewis).

Each loader reads raw files from ``data/raw/<source>/`` (how to get them:
docs/data_sources.md) and returns a list of posts::

    {"id": "weibo-000123", "source": "weibo_senti_100k", "pair": "zh-en",
     "date": "2019-01", "raw": "the text exactly as published"}

``date`` is the day the post was written or, when the source has no dates
for single posts, the date by which the corpus was already public. It is
the evidence that the text is older than ChatGPT, so every post needs one.

Later steps (candidates, screening, normalize, blocks) turn posts into
records in the shared format. All loaders are still to be written.
"""

from __future__ import annotations

from pathlib import Path


def load_weibo_senti_100k(raw_dir: str | Path) -> list[dict]:
    """Sina Weibo posts (pair "zh-en"), column ``review`` of weibo_senti_100k.csv.

    We use the text only, not the sentiment labels. The corpus has no dates
    for single posts: use "2019-01", when it was already listed publicly.
    """
    raise NotImplementedError


def load_reddit(raw_dir: str | Path, subreddit: str, pair: str) -> list[dict]:
    """Reddit comments exported with Arctic Shift, e.g. r/China_irl ("zh-en").

    Use ``created_utc`` as the date and keep only comments before
    2022-11-30. Drop "[deleted]" and "[removed]".
    """
    raise NotImplementedError


def load_calvillo2020(raw_dir: str | Path) -> list[dict]:
    """Chinese-English forum sentences of Calvillo et al. (2020), for Block B.

    The file has 1,476 rows with ``sent_type`` "code-switch" (text in
    ``original_sentence``, a human Chinese translation in ``translation``)
    and 1,476 matched "non-code-switch" control sentences (linked by
    ``aligned_to``). Return one post per code-switched sentence, with two
    extra keys: ``translation`` and ``control``.

    The corpus is word-segmented: remove the spaces between Chinese words.
    It is also lower-cased, so Block B lower-cases every text.
    """
    raise NotImplementedError


def load_korean_comments(raw_dir: str | Path, source: str) -> list[dict]:
    """Korean comments (pair "ko-en") for Block C: "beep", "nsmc" or "kote".

    Only needed if Korean-English passes its gate
    (docs/research_plan.md, section 5).
    """
    raise NotImplementedError


LOADERS = {
    "weibo_senti_100k": load_weibo_senti_100k,
    "reddit": load_reddit,
    "calvillo2020": load_calvillo2020,
    "korean_comments": load_korean_comments,
}
