"""Train the trigram LM and write per-token surprisals (HANDOVER.md, step 5).

    python scripts/train_lm.py              # tune, train, save, write surprisals
    python scripts/train_lm.py --surprisals-only

1. Trains on data/processed/lm_pool.jsonl (human posts in no split).
2. Tunes k (add-k) and the discount (Kneser-Ney) by perplexity on the human
   posts of the Block A dev split, and writes every setting's perplexity to
   results/tables/lm_perplexity.json.
3. Saves the best model of each kind to models/ (git-ignored).
4. Writes the surprisals of every Block A and B text (human and AI, every
   split) under the best model to data/processed/surprisal.jsonl as
   {"id", "surprisals"}. Run it again after generation to cover the AI texts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from csdetect.io import read_jsonl, write_jsonl  # noqa: E402
from csdetect.lm.trigram import TrigramLM  # noqa: E402

PROCESSED = REPO_ROOT / "data" / "processed"
MODELS = REPO_ROOT / "models"
TABLES = REPO_ROOT / "results" / "tables"
K_GRID = (1.0, 0.1, 0.01, 0.003, 0.001, 0.0003, 0.0001)
D_GRID = (None, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)


def all_records() -> list[dict]:
    records = []
    for prefix in ("block", "ai_block"):
        for block in ("a", "b"):
            for split in ("train", "dev", "test"):
                path = PROCESSED / f"{prefix}_{block}_{split}.jsonl"
                if path.exists():
                    records += read_jsonl(path)
    return records


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--surprisals-only", action="store_true")
    args = parser.parse_args(argv)
    best_path = MODELS / "trigram_kn.pkl"

    if not args.surprisals_only:
        pool = [r["tokens"] for r in read_jsonl(PROCESSED / "lm_pool.jsonl")]
        dev = [r["tokens"] for r in read_jsonl(PROCESSED / "block_a_dev.jsonl") if r["provenance"] == "human"]
        print(f"pool: {len(pool):,} texts, {sum(map(len, pool)):,} tokens; dev: {len(dev)} human posts", flush=True)
        results = {"pool_texts": len(pool), "pool_tokens": sum(map(len, pool)), "dev_texts": len(dev),
                   "add_k": {}, "kn": {}}
        best = {}
        for smoothing, grid, param in (("add_k", K_GRID, "k"), ("kn", D_GRID, "discount")):
            for value in grid:
                t = time.time()
                lm = TrigramLM(smoothing=smoothing, min_count=2, **{param: value}).fit(pool)
                ppl = lm.corpus_perplexity(dev)
                label = "ney" if value is None else str(value)
                results[smoothing][label] = round(ppl, 2)
                print(f"  {smoothing:<5} {param}={label:<6} dev perplexity {ppl:9.2f} ({time.time() - t:.0f}s)", flush=True)
                if smoothing not in best or ppl < best[smoothing][0]:
                    best[smoothing] = (ppl, lm, label)
        for smoothing, (ppl, lm, label) in best.items():
            lm.save(MODELS / f"trigram_{'addk' if smoothing == 'add_k' else 'kn'}.pkl")
            results[f"best_{smoothing}"] = {"setting": label, "dev_perplexity": round(ppl, 2), **lm.describe()}
        TABLES.mkdir(parents=True, exist_ok=True)
        (TABLES / "lm_perplexity.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps({k: results[k] for k in ("best_add_k", "best_kn")}, indent=2))

    lm = TrigramLM.load(best_path)
    records = all_records()
    write_jsonl([{"id": r["id"], "surprisals": [round(x, 4) for x in lm.surprisals(r["tokens"])]} for r in records],
                PROCESSED / "surprisal.jsonl")
    print(f"surprisals for {len(records)} texts -> data/processed/surprisal.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
