"""Download every raw data source into data/raw/.

Each source has its own script in scripts/fetch/ (see docs/data_sources.md);
this one runs them in turn. Files already on disk are skipped, so it is safe
to re-run.

Usage (from the repository root):

    python scripts/fetch_all.py                    # fetch everything that is missing
    python scripts/fetch_all.py --only weibo calvillo

The GitHub files come from pinned commits, so a fresh download gives exactly
the team's files. The Reddit comments come from a live archive and may differ
slightly when fetched again, so the usual way to get the data is to unzip the
team's shared copy of data/raw/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "fetch"))

import beep  # noqa: E402
import calvillo  # noqa: E402
import kote  # noqa: E402
import nsmc  # noqa: E402
import reddit  # noqa: E402
import weibo  # noqa: E402
from _common import RAW_DIR  # noqa: E402

FETCHERS = {"weibo": weibo, "reddit": reddit, "calvillo": calvillo, "beep": beep, "nsmc": nsmc, "kote": kote}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="+", choices=FETCHERS, help="sources to fetch (default: all)")
    ap.add_argument("--force", action="store_true", help="download again even if files exist")
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="where the raw data goes (default: data/raw)")
    a = ap.parse_args()
    raw_dir = a.raw_dir.resolve()
    for name in a.only or FETCHERS:
        print(f"[{name}]")
        FETCHERS[name].fetch(raw_dir, force=a.force)
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
