"""Load the Korean comment corpora as posts (docs/data_sources.md, "Korean-English").

Each post is a dict ``{"id", "source", "pair", "date", "raw"}``, the same shape as the
Chinese loaders in ``csdetect.data.loaders``, so the rest of the pipeline treats them alike.

| source | file in data/raw/                      | text column         | date used   |
|--------|----------------------------------------|---------------------|-------------|
| beep   | beep/unlabeled_comments_1.txt .. _5.txt | the whole line      | 2020-07     |
| nsmc   | nsmc/ratings.txt (tab-separated)        | ``document``        | 2016-06     |
| kote   | kote/train.tsv (tab-separated, no head) | the second column   | 2022-05     |

None of the corpora dates single comments, so each gets the latest date its release
allows (the repository's last change, or the paper's date for KOTE). All are older than
ChatGPT (30 November 2022), which is what makes them human for the answer key.
"""

from __future__ import annotations

from pathlib import Path

PAIR = "ko-en"
SOURCES = ("beep", "nsmc", "kote")
DATES = {"beep": "2020-07", "nsmc": "2016-06", "kote": "2022-05"}
BEEP_FILES = tuple(f"unlabeled_comments_{i}.txt" for i in range(1, 6))


def _post(post_id: str, source: str, raw: str) -> dict:
    return {"id": post_id, "source": source, "pair": PAIR, "date": DATES[source], "raw": raw}


def load_beep(raw_dir: str | Path, max_files: int = len(BEEP_FILES)) -> list[dict]:
    """BEEP! unlabeled comments on entertainment news, one comment per line.

    The ids number the lines of each file: ``beep-1-0000001`` is line 1 of file 1.
    The corpus was collected for hate-speech research and has no labels here, so
    offensive comments are not removed by the loader (see docs/korean_plan.md).
    """
    posts = []
    for n, name in enumerate(BEEP_FILES[:max_files], start=1):
        path = Path(raw_dir) / "beep" / name
        with open(path, encoding="utf-8", errors="replace") as f:
            for line_no, line in enumerate(f, start=1):
                text = line.strip()
                if text:
                    posts.append(_post(f"beep-{n}-{line_no:07d}", "beep", text))
    return posts


def load_nsmc(raw_dir: str | Path) -> list[dict]:
    """Naver film reviews (NSMC), column ``document`` of ratings.txt; the rating is not used."""
    path = Path(raw_dir) / "nsmc" / "ratings.txt"
    posts = []
    with open(path, encoding="utf-8", errors="replace") as f:
        header = f.readline().rstrip("\n").split("\t")
        id_col, text_col = header.index("id"), header.index("document")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) > text_col and parts[text_col].strip():
                posts.append(_post(f"nsmc-{parts[id_col]}", "nsmc", parts[text_col].strip()))
    return posts


def load_kote(raw_dir: str | Path) -> list[dict]:
    """KOTE comments, the second column of train.tsv (id, text, emotion labels); labels are not used."""
    path = Path(raw_dir) / "kote" / "train.tsv"
    posts = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1].strip():
                posts.append(_post(f"kote-{parts[0]}", "kote", parts[1].strip()))
    return posts


LOADERS = {"beep": load_beep, "nsmc": load_nsmc, "kote": load_kote}


def load_korean(raw_dir: str | Path, sources=SOURCES) -> list[dict]:
    """Every post of the given sources, in source order; ids are unique across sources."""
    posts = []
    for source in sources:
        posts.extend(LOADERS[source](raw_dir))
    ids = [p["id"] for p in posts]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate post ids across the Korean sources")
    return posts
