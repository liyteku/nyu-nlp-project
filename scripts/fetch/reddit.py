"""Fetch r/China_irl comments from the Arctic Shift API into data/raw/reddit_china_irl/ (Block A).

Samples the first DAYS days of every month from START to the ChatGPT cut-off
(comments must be created before 30 November 2022). One JSONL file per month,
one comment per line: {"id", "body", "created_utc"}. Deleted and removed
comments are dropped. Months already on disk are skipped, so it can be re-run;
with --force every month is fetched again.

Unlike the GitHub sources this cannot be pinned: the archive may lose
comments over time, so a re-run can differ. Use the team's shared copy.

    python scripts/fetch/reddit.py [--start 2020-01] [--days 3] [--force]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
import urllib.parse
from pathlib import Path

from _common import RAW_DIR, open_url

SOURCE = "reddit_china_irl"
SUBREDDIT = "China_irl"
START = "2020-01"
DAYS = 3
API = "https://arctic-shift.photon-reddit.com/api/comments/search"
CUTOFF = dt.datetime(2022, 11, 30, tzinfo=dt.timezone.utc)


def _get(params: dict, tries: int = 5) -> list[dict]:
    url = API + "?" + urllib.parse.urlencode(params)
    for i in range(tries):
        try:
            with open_url(url) as r:
                d = json.load(r)
            if d.get("error"):
                raise RuntimeError(d["error"])
            return d["data"] or []
        except Exception as e:  # network hiccup or rate limit; the API sometimes answers 422
            print(f"  retry {i + 1}: {e}", flush=True)
            time.sleep(5 * (i + 1))
    raise RuntimeError("giving up on " + url)


def _fetch_window(start: dt.datetime, end: dt.datetime) -> list[dict]:
    after, rows = int(start.timestamp()), []
    end_ts = int(end.timestamp())
    while True:
        page = _get({"subreddit": SUBREDDIT, "after": after, "before": end_ts,
                     "limit": 100, "sort": "asc", "fields": "id,body,created_utc"})
        if not page:
            return rows
        rows += page
        last = max(c["created_utc"] for c in page)
        if last <= after or len(page) < 100:
            return rows
        after = last
        time.sleep(0.5)


def fetch(raw_dir: Path = RAW_DIR, force: bool = False, start: str = START, days: int = DAYS) -> None:
    out = raw_dir / SOURCE
    out.mkdir(parents=True, exist_ok=True)
    y, m = map(int, start.split("-"))
    while True:
        begin = dt.datetime(y, m, 1, tzinfo=dt.timezone.utc)
        if begin >= CUTOFF:
            break
        end = min(begin + dt.timedelta(days=days), CUTOFF)
        path = out / f"{y:04d}-{m:02d}.jsonl"
        if path.exists() and not force:
            print(f"  skip   {SOURCE}/{path.name} (already there)")
        else:
            seen, kept = set(), []
            for c in _fetch_window(begin, end):
                if c["id"] in seen or c["body"] in ("[deleted]", "[removed]"):
                    continue
                seen.add(c["id"])
                kept.append(c)
            tmp = path.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as f:
                for c in kept:
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")
            tmp.replace(path)
            print(f"  got    {SOURCE}/{path.name} ({len(kept):,} comments)", flush=True)
        m += 1
        if m == 13:
            y, m = y + 1, 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", default=START, help="first month, YYYY-MM")
    ap.add_argument("--days", type=int, default=DAYS, help="days sampled per month")
    ap.add_argument("--force", action="store_true", help="fetch months that are already on disk again")
    a = ap.parse_args()
    fetch(force=a.force, start=a.start, days=a.days)
