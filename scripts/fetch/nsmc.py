"""Fetch NSMC into data/raw/nsmc/ (Block C).

Naver film reviews, 200,000 rows; text in column ``document``. Only
ratings.txt: a full clone pulls thousands of raw files. CC0.

    python scripts/fetch/nsmc.py [--force]
"""

from __future__ import annotations

import sys
from pathlib import Path

from _common import RAW_DIR, fetch_files, github_raw

SOURCE = "nsmc"
REPO, COMMIT = "e9t/nsmc", "cc0670e872d4ac27bfe36c87456783004b39ef6c"
FILES = [(github_raw(REPO, COMMIT, "ratings.txt"), "ratings.txt")]


def fetch(raw_dir: Path = RAW_DIR, force: bool = False) -> None:
    fetch_files(raw_dir, SOURCE, FILES, force)


if __name__ == "__main__":
    fetch(force="--force" in sys.argv)
