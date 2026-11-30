"""Counts for docs/data_sources.md, computed from the raw snapshot (every number in a document comes from code).

    python scripts/source_stats.py      # writes results/tables/source_stats.json

For Weibo and Reddit: posts loaded; B and C candidates by the candidate rule on the
raw text and on the normalized text; rule levels and Block A filter reasons. For
Calvillo et al. (2020): rows and groups kept for Block B.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from csdetect.data.candidates import RULE_VERSION, is_candidate  # noqa: E402
from csdetect.data.prepared import load_prepared  # noqa: E402

OUT = REPO_ROOT / "results" / "tables" / "source_stats.json"


def main() -> int:
    prepared = load_prepared(verbose=False)
    stats = {"level_rule": RULE_VERSION}
    for source in ("weibo_senti_100k", "reddit_china_irl"):
        posts = [p for p in prepared if p["source"] == source]
        raw_b = sum(is_candidate(p["raw"], "zh-en") for p in posts)
        raw_c = sum(is_candidate(p["raw"], "zh-en", strict=True) for p in posts)
        norm_b = sum(bool(p["text"]) and is_candidate(p["text"], "zh-en") for p in posts)
        norm_c = sum(bool(p["text"]) and is_candidate(p["text"], "zh-en", strict=True) for p in posts)
        eligible = [p for p in posts if not p["reasons"]]
        stats[source] = {
            "posts": len(posts),
            "candidates_raw": {"B": raw_b, "C": raw_c},
            "candidates_normalized": {"B": norm_b, "C": norm_c},
            "filter_reasons": dict(Counter(r for p in posts for r in p["reasons"]).most_common()),
            "eligible_for_block_a": len(eligible),
            "eligible_by_level": dict(sorted(Counter(p["level"] for p in eligible).items())),
            "eligible_without_latin": sum(1 for p in eligible if not p["has_latin"]),
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
