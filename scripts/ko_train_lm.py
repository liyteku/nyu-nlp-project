"""Train the Korean trigram LM and write per-token surprisals (docs/korean_plan.md, step 5).

    python scripts/ko_train_lm.py

The same model as the Chinese one (``csdetect.lm.trigram.TrigramLM``, written from scratch),
trained on data/processed/ko/lm_pool.jsonl: human Korean comments that are in neither Block C
nor the training pool, so no evaluated text is ever seen. Korean tokens are space-separated
words with their particles attached (영화는, 영화가), so the vocabulary is larger and sparser
than for Chinese; Kneser-Ney smoothing copes with that best.

1. Tunes the discount (Kneser-Ney) and k (add-k) by perplexity on Block C's dev human
   comments; every setting's perplexity goes to results/korean/lm_perplexity.json.
2. Saves the best Kneser-Ney model to models/trigram_ko_kn.pkl (git-ignored).
3. Writes the surprisals of every Korean record (Block C dev and test, training pool, human
   and AI) to data/processed/ko/surprisal.jsonl as {"id", "surprisals"}: a feature for the
   detector (G2, G3), not a result, so the test texts are included. Run it again after
   generation to cover the AI comments.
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

KO = REPO_ROOT / "data" / "processed" / "ko"
MODEL = REPO_ROOT / "models" / "trigram_ko_kn.pkl"
TABLE = REPO_ROOT / "results" / "korean" / "lm_perplexity.json"
K_GRID = (0.1, 0.01, 0.001)
D_GRID = (None, 0.6, 0.75, 0.9)
FILES = ("block_c_dev.jsonl", "block_c_test.jsonl", "train_pool.jsonl",
         "ai_block_c_dev.jsonl", "ai_block_c_test.jsonl", "ai_train_pool.jsonl")


def all_records() -> list[dict]:
    return [r for f in FILES if (KO / f).exists() for r in read_jsonl(KO / f)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--surprisals-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.surprisals_only:
        pool = [r["tokens"] for r in read_jsonl(KO / "lm_pool.jsonl")]
        dev = [r["tokens"] for r in read_jsonl(KO / "block_c_dev.jsonl") if r["provenance"] == "human"]
        print(f"pool: {len(pool):,} comments, {sum(map(len, pool)):,} tokens; dev: {len(dev)} human comments", flush=True)
        results = {"pool_texts": len(pool), "pool_tokens": sum(map(len, pool)), "dev_texts": len(dev), "add_k": {}, "kn": {}}
        best = None
        for smoothing, grid, param in (("add_k", K_GRID, "k"), ("kn", D_GRID, "discount")):
            for value in grid:
                t = time.time()
                lm = TrigramLM(smoothing=smoothing, min_count=2, **{param: value}).fit(pool)
                ppl = lm.corpus_perplexity(dev)
                label = "ney" if value is None else str(value)
                results[smoothing][label] = round(ppl, 2)
                print(f"  {smoothing:<5} {param}={label:<6} dev perplexity {ppl:10.2f} ({time.time() - t:.0f}s)", flush=True)
                if smoothing == "kn" and (best is None or ppl < best[0]):
                    best = (ppl, lm, label)
        best[1].save(MODEL)
        results["best_kn"] = {"setting": best[2], "dev_perplexity": round(best[0], 2), **best[1].describe()}
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        TABLE.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps(results["best_kn"], indent=2))
    lm = TrigramLM.load(MODEL)
    records = all_records()
    write_jsonl([{"id": r["id"], "surprisals": [round(x, 4) for x in lm.surprisals(r["tokens"])]} for r in records],
                KO / "surprisal.jsonl")
    print(f"surprisals for {len(records)} records -> data/processed/ko/surprisal.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
