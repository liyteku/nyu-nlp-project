"""Shared helpers for the fetch scripts in this folder.

Each fetch script downloads one source into data/raw/<source>/ and exposes

    SOURCE              the folder name under data/raw/
    fetch(raw_dir, force=False)

Files that already exist are skipped unless ``force`` is set, so every script
can be re-run safely. GitHub files are fetched from a pinned commit, so a
re-run gets exactly the same bytes even if the repository changes later.
"""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
USER_AGENT = "csdetect-research-fetch/0.1"


def github_raw(repo: str, commit: str, path: str) -> str:
    return f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"


def open_url(url: str, timeout: int = 60):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(req, timeout=timeout)


def download(url: str, dest: Path, force: bool = False, tries: int = 4) -> bool:
    """Download ``url`` to ``dest``. Return True if it was downloaded, False if skipped."""
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  skip   {dest.relative_to(dest.parents[1])} (already there)")
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for i in range(tries):
        try:
            with open_url(url, timeout=120) as r, part.open("wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            part.replace(dest)
            print(f"  got    {dest.relative_to(dest.parents[1])} ({dest.stat().st_size:,} bytes)")
            return True
        except Exception as e:  # network hiccup
            print(f"  retry {i + 1}: {e}")
            time.sleep(5 * (i + 1))
    part.unlink(missing_ok=True)
    raise RuntimeError(f"could not download {url}")


def fetch_files(raw_dir: Path, source: str, files: list[tuple[str, str]], force: bool = False) -> None:
    """Download each (url, file name) pair into raw_dir/source/."""
    for url, name in files:
        download(url, raw_dir / source / name, force=force)

