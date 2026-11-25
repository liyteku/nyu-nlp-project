"""Fetch the BEEP! unlabeled comments into data/raw/beep/ (Block C).

2,033,893 Korean entertainment-news comments in five files, one comment per
line (about 237 MB). CC BY-SA 4.0.

    python scripts/fetch/beep.py [--force]
"""

from __future__ import annotations

import sys
from pathlib import Path

from _common import RAW_DIR, fetch_files, github_raw

SOURCE = "beep"
REPO, COMMIT = "kocohub/korean-hate-speech", "f8d05dce2b22007bb149e5139c0060c68ad8f94b"
FILES = [(github_raw(REPO, COMMIT, f"unlabeled/unlabeled_comments_{i}.txt"), f"unlabeled_comments_{i}.txt")
         for i in range(1, 6)]


def fetch(raw_dir: Path = RAW_DIR, force: bool = False) -> None:
    fetch_files(raw_dir, SOURCE, FILES, force)


if __name__ == "__main__":
    fetch(force="--force" in sys.argv)
