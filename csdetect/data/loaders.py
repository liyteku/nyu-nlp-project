"""Read each human-written source into simple post dicts (owner: Lewis).

Each loader reads raw files from ``<raw_dir>/<source>/`` (``raw_dir`` is
usually ``data/raw``; how to get the files: docs/data_sources.md) and
returns a list of posts::

    {"id": "weibo-000123", "source": "weibo_senti_100k", "pair": "zh-en",
     "date": "2019-01", "raw": "the text exactly as published"}

``date`` is the day the post was written or, when the source has no dates
for single posts, the date by which the corpus was already public. It is
the evidence that the text is older than ChatGPT, so every post needs one.

Ids point back into the public files, so that we can publish row numbers
instead of text:

    weibo-<row>                    0-based data row of weibo_senti_100k.csv (header not counted)
    reddit-<comment id>            the Reddit comment id
    calvillo-<university>_<id>     the code-switched row of the Calvillo et al. file

Later steps (normalize, the code-switching level, blocks) turn posts into
records in the shared format.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import re
from pathlib import Path

HUMAN_CUTOFF_UTC = dt.datetime(2022, 11, 30, tzinfo=dt.timezone.utc)

WEIBO_DATE = "2019-01"     # the corpus was listed publicly by January 2019
CALVILLO_DATE = "2018-11"  # the file names show September-November 2018
CALVILLO_FILE = "11152019_two_entropies_appended_input_R_v4.csv"


def load_weibo_senti_100k(raw_dir: str | Path) -> list[dict]:
    """Sina Weibo posts (pair "zh-en"), column ``review`` of weibo_senti_100k.csv.

    We use the text only, not the sentiment labels. The corpus has no dates
    for single posts: use "2019-01", when it was already listed publicly.
    """
    path = Path(raw_dir) / "weibo_senti_100k" / "weibo_senti_100k.csv"
    with open(path, encoding="utf-8", newline="") as f:
        return [
            {"id": f"weibo-{row:06d}", "source": "weibo_senti_100k", "pair": "zh-en",
             "date": WEIBO_DATE, "raw": record["review"]}
            for row, record in enumerate(csv.DictReader(f))
        ]


def load_reddit(raw_dir: str | Path, subreddit: str = "China_irl", pair: str = "zh-en") -> list[dict]:
    """Reddit comments exported with Arctic Shift, e.g. r/China_irl ("zh-en").

    Reads every ``*.jsonl`` file in ``<raw_dir>/reddit_<subreddit in lower
    case>/`` (one comment per line: ``id``, ``body``, ``created_utc``). Uses
    the UTC day of ``created_utc`` as the date and keeps only comments
    created before 2022-11-30T00:00:00Z. Drops "[deleted]", "[removed]",
    empty bodies and repeated ids.
    """
    source = f"reddit_{subreddit.lower()}"
    posts, seen = [], set()
    for path in sorted((Path(raw_dir) / source).glob("*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                comment = json.loads(line)
                body = comment.get("body") or ""
                if comment["id"] in seen or not body.strip() or body.strip() in ("[deleted]", "[removed]"):
                    continue
                created = dt.datetime.fromtimestamp(int(float(comment["created_utc"])), tz=dt.timezone.utc)
                if created >= HUMAN_CUTOFF_UTC:
                    continue
                seen.add(comment["id"])
                posts.append({
                    "id": f"reddit-{comment['id']}", "source": source, "pair": pair,
                    "date": created.strftime("%Y-%m-%d"), "raw": body,
                })
    return posts


def load_calvillo2020(raw_dir: str | Path) -> list[dict]:
    """Chinese-English forum sentences of Calvillo et al. (2020), for Block B.

    The file has 1,476 rows with ``sent_type`` "code-switch" (the sentence in
    ``original_sentence``, a human Chinese translation in ``translation``)
    and 1,476 matched "non-code-switch" control sentences, whose text is in
    ``translation`` (``original_sentence`` is blank). Rows are keyed by
    ``<university>_<sent_id>``; the two kinds of rows have separate keys
    (105 keys occur once as each kind), and ``aligned_to`` links each
    code-switched row to its control row one to one, in both directions.

    Returns one post per code-switched sentence, with three extra keys:
    ``translation``, ``control`` and ``control_key``.

    The corpus is word-segmented: spaces are removed except between two
    Latin letters or digits ("parking is free" keeps its spaces). It is
    also lower-cased, so Block B lower-cases every text.
    """
    path = Path(raw_dir) / "calvillo2020" / CALVILLO_FILE
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    key = lambda row: f"{row['university']}_{row['sent_id']}"  # noqa: E731
    switched = {key(r): r for r in rows if r["sent_type"] == "code-switch"}
    controls = {key(r): r for r in rows if r["sent_type"] == "non-code-switch"}
    if len(switched) + len(controls) != len(rows):
        raise ValueError(f"{path}: a key occurs twice within one sentence type")

    posts = []
    for k, row in switched.items():
        control = controls.get(row["aligned_to"])
        if control is None or control["aligned_to"] != k:
            raise ValueError(f"{path}: {k} and its control {row['aligned_to']} are not linked both ways")
        posts.append({
            "id": f"calvillo-{k}", "source": "calvillo2020", "pair": "zh-en", "date": CALVILLO_DATE,
            "raw": desegment(row["original_sentence"]),
            "translation": desegment(row["translation"]),
            "control": desegment(control["translation"]),
            "control_key": row["aligned_to"],
        })
    if len({p["control_key"] for p in posts}) != len(posts):
        raise ValueError(f"{path}: a control sentence is linked to two code-switched sentences")
    return posts


def load_korean_comments(raw_dir: str | Path, source: str) -> list[dict]:
    """Korean comments (pair "ko-en") for Block C: "beep", "nsmc" or "kote".

    Deferred with Block C (docs/research_plan.md, section 12).
    """
    raise NotImplementedError


_SEGMENT_SPACE = re.compile(r"(?<![A-Za-z0-9]) | (?![A-Za-z0-9])")


def desegment(text: str) -> str:
    """Undo word segmentation: drop every space that does not sit between two
    Latin letters or digits.

    >>> desegment("apartment 有 停车场 ， parking is free ；")
    'apartment有停车场，parking is free；'
    """
    return _SEGMENT_SPACE.sub("", " ".join(text.split()))


LOADERS = {
    "weibo_senti_100k": load_weibo_senti_100k,
    "reddit_china_irl": load_reddit,
    "calvillo2020": load_calvillo2020,
    "korean_comments": load_korean_comments,
}
