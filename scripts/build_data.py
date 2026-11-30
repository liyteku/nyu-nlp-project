"""Build the human side of Blocks A and B, the splits and the LM pool (HANDOVER.md, step 4).

    python scripts/build_data.py [--per-source 750] [--seed 0]

Writes to data/processed/ (outside git):

    block_a_train.jsonl, block_a_dev.jsonl   human records of Block A
    block_a_test.jsonl                       the sealed test split: read only by
                                             generation and the final run
    block_b_dev.jsonl, block_b_test.jsonl    Block B (Calvillo et al. 2020); test sealed
    lm_pool.jsonl                            {id, source, tokens}: LM training texts
    build_summary.json                       every count, for docs/data_sources.md

Block A, per source (Weibo, Reddit):
  * code-switched: posts that pass every filter (csdetect.data.blocks) and
    have rule level 1 or 2; one post per normalized text; a random sample
    of ``--per-source``;
  * monolingual: posts that pass every filter and contain no Latin letter
    at all, one per normalized text, matched in length to the
    code-switched posts of the same source.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from csdetect.data.blocks import (  # noqa: E402
    MAX_CHARS, MIN_CHARS, calvillo_triples, cap_sources, length_matched_sample, lm_pool, make_human_record,
)
from csdetect.data.candidates import RULE_VERSION  # noqa: E402
from csdetect.data.loaders import load_calvillo2020  # noqa: E402
from csdetect.data.prepared import RAW_DIR, load_prepared  # noqa: E402
from csdetect.evaluation.splits import grouped_split  # noqa: E402
from csdetect.io import write_jsonl  # noqa: E402
from csdetect.schema import validate_records  # noqa: E402

OUT = REPO_ROOT / "data" / "processed"
SOURCES = ("weibo_senti_100k", "reddit_china_irl")


def unique_by_text(posts):
    seen, out = set(), []
    for post in sorted(posts, key=lambda p: p["id"]):
        if post["text"] not in seen:
            seen.add(post["text"])
            out.append(post)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-source", type=int, default=750)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    rng = random.Random(args.seed)
    summary: dict = {"seed": args.seed, "per_source": args.per_source, "length_limits": [MIN_CHARS, MAX_CHARS],
                     "level_rule": RULE_VERSION}

    prepared = load_prepared()
    summary["loaded"] = dict(Counter(p["source"] for p in prepared))
    summary["drop_reasons"] = {
        source: dict(Counter(r for p in prepared if p["source"] == source for r in p["reasons"]).most_common())
        for source in SOURCES
    }

    cs_records, mono_pool, pools = [], [], {}
    for source in SOURCES:
        eligible = [p for p in prepared if p["source"] == source and not p["reasons"]]
        cs = unique_by_text([p for p in eligible if p["level"] >= 1])
        mono = unique_by_text([p for p in eligible if not p["has_latin"]])
        pools[source] = {"eligible": len(eligible), "cs_unique": len(cs), "mono_unique": len(mono),
                         "cs_levels": dict(Counter(p["level"] for p in cs))}
        if len(cs) < args.per_source:
            print(f"warning: only {len(cs)} code-switched posts for {source}")
        chosen = rng.sample(cs, min(args.per_source, len(cs)))
        cs_records += [make_human_record(p, "A", "cs", cs_level=p["level"]) for p in sorted(chosen, key=lambda p: p["id"])]
        mono_pool += mono
    summary["pools"] = pools
    cs_records = cap_sources(cs_records, max_share=0.5, seed=args.seed)
    mono_posts = length_matched_sample(cs_records, mono_pool, seed=args.seed)
    mono_records = [make_human_record(p, "A", "mono") for p in sorted(mono_posts, key=lambda p: p["id"])]
    block_a = grouped_split(cs_records + mono_records, seed=args.seed)

    block_b = grouped_split(calvillo_triples(load_calvillo2020(RAW_DIR)), seed=args.seed)

    problems = validate_records(block_a + block_b, check_groups=True)
    if problems:
        for p in problems[:20]:
            print("INVALID", p)
        return 1

    OUT.mkdir(parents=True, exist_ok=True)
    for block, records in (("a", block_a), ("b", block_b)):
        for split in ("train", "dev", "test"):
            part = [r for r in records if r["split"] == split]
            if part:
                write_jsonl(part, OUT / f"block_{block}_{split}.jsonl")
    block_a_texts = {r["text"] for r in block_a}
    pool = lm_pool(prepared, block_a_texts)
    write_jsonl(pool, OUT / "lm_pool.jsonl")

    def count(records):
        c = Counter((r["split"], r["source"], r["condition"]) for r in records if r["version"] == "original")
        return {f"{s}/{src}/{cond}": n for (s, src, cond), n in sorted(c.items())}

    summary["block_a"] = count(block_a)
    summary["block_a_cs_levels"] = dict(Counter((r["source"], r["cs_level"]) for r in block_a if r["condition"] == "cs").most_common())
    summary["block_a_cs_levels"] = {f"{s}/{lvl}": n for (s, lvl), n in summary["block_a_cs_levels"].items()}
    summary["block_a_length_mean"] = {
        f"{src}/{cond}": round(sum(len(r["text"]) for r in block_a if r["source"] == src and r["condition"] == cond)
                               / max(1, sum(1 for r in block_a if r["source"] == src and r["condition"] == cond)), 1)
        for src in SOURCES for cond in ("cs", "mono")
    }
    summary["block_b_groups"] = dict(Counter(r["split"] for r in block_b if r["version"] == "original"))
    summary["block_b_dropped"] = 1476 - sum(summary["block_b_groups"].values())
    summary["lm_pool"] = {"texts": len(pool), "tokens": sum(len(p["tokens"]) for p in pool),
                          "by_source": dict(Counter(p["source"] for p in pool))}
    (OUT / "build_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
