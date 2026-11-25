"""Fetch the Calvillo et al. (2020) sentences into data/raw/calvillo2020/ (Block B).

Only the one analysis file: 1,476 code-switched sentences with their human
translations and 1,476 matched Chinese-only control sentences. The rest of
the repository holds Mechanical Turk worker and payment records, so never
clone or copy it (docs/data_sources.md).

    python scripts/fetch/calvillo.py [--force]
"""

from __future__ import annotations

import sys
from pathlib import Path

from _common import RAW_DIR, fetch_files, github_raw

SOURCE = "calvillo2020"
REPO, COMMIT = "lfang1/CodeSwitchingResearch", "80757512bc86c386302269f070b2a5e7fe57dfa2"
NAME = "11152019_two_entropies_appended_input_R_v4.csv"
FILES = [(github_raw(REPO, COMMIT, NAME), NAME)]


def fetch(raw_dir: Path = RAW_DIR, force: bool = False) -> None:
    fetch_files(raw_dir, SOURCE, FILES, force)


if __name__ == "__main__":
    fetch(force="--force" in sys.argv)
