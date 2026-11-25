"""Fetch weibo_senti_100k into data/raw/weibo_senti_100k/ (Block A).

Sina Weibo posts, 119,988 rows; use column ``review`` only and discard the
sentiment labels (docs/data_sources.md).

    python scripts/fetch/weibo.py [--force]
"""

from __future__ import annotations

import sys
from pathlib import Path

from _common import RAW_DIR, fetch_files, github_raw

SOURCE = "weibo_senti_100k"
REPO, COMMIT = "WAng91An/sentiment_classification_pytorch", "44cf0e51917c176e58662906f9a52cf0813a380c"
FILES = [(github_raw(REPO, COMMIT, "data/weibo_senti_100k.csv"), "weibo_senti_100k.csv")]


def fetch(raw_dir: Path = RAW_DIR, force: bool = False) -> None:
    fetch_files(raw_dir, SOURCE, FILES, force)


if __name__ == "__main__":
    fetch(force="--force" in sys.argv)
