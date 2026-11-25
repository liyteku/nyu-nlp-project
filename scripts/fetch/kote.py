"""Fetch KOTE into data/raw/kote/ (Block C).

Korean comments from several platforms; train.tsv has 40,000 rows, text in
the second column. MIT.

    python scripts/fetch/kote.py [--force]
"""

from __future__ import annotations

import sys
from pathlib import Path

from _common import RAW_DIR, fetch_files, github_raw

SOURCE = "kote"
REPO, COMMIT = "searle-j/KOTE", "cafd2c3f54a6f4b25ac74eaa02a2e76c3ef8c977"
FILES = [(github_raw(REPO, COMMIT, "train.tsv"), "train.tsv")]


def fetch(raw_dir: Path = RAW_DIR, force: bool = False) -> None:
    fetch_files(raw_dir, SOURCE, FILES, force)


if __name__ == "__main__":
    fetch(force="--force" in sys.argv)
