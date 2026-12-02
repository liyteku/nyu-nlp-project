"""Our maxent detector for Korean, its ablation and the shortcut probes (docs/korean_plan.md, step 5).

    python scripts/ko_detector.py            # train on the training pool, tune and report on dev
    python scripts/ko_detector.py --final    # also score the test split with the frozen settings (once)

The detector of the Chinese blocks (scripts/our_detector.py: our numpy logistic regression on
character and word n-grams, G1; trigram-LM surprisals, G2; code-switching features, G3),
unchanged, on Korean comments. Its ``Featurizer`` is imported, not copied, so the two stay the
same method. Every feature is computed from ``csdetect.schema.detector_input`` (text, tokens,
pair); G3's script tags already know Hangul and the mixed tokens (deadline이라서).

Training data: the code-switched human comments of the training pool and the AI comments
written for them. The L2 strength of each configuration is chosen by AUROC on Block C's
code-switched dev comments and then frozen. Probes (length, format, share of English alone)
run on dev only: an AUROC above 0.6 is an alarm that a shortcut separates the classes.

Scores go to results/korean/scores/maxent_<config>.jsonl ({"id", "score"}); the table to
results/korean/our_detector_<split>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from csdetect.detector.classifier import LogisticRegression  # noqa: E402
from csdetect.evaluation.metrics import auroc  # noqa: E402
from csdetect.io import read_jsonl, write_jsonl  # noqa: E402
from our_detector import CONFIGS, L2_GRID, Featurizer, labels  # noqa: E402

KO = REPO_ROOT / "data" / "processed" / "ko"
OUT = REPO_ROOT / "results" / "korean"
RUN = ("G1", "G1+G2", "G1+G2+G3", "G3", "G1-nopunct", "probe_length", "probe_format", "probe_english_share")


def load(*files: str) -> list[dict]:
    return [r for f in files if (KO / f).exists() for r in read_jsonl(KO / f)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--final", action="store_true", help="also score the test split (the one final run)")
    args = parser.parse_args(argv)
    train = [r for r in load("train_pool.jsonl", "ai_train_pool.jsonl") if r["condition"] == "cs"]
    dev = load("block_c_dev.jsonl", "ai_block_c_dev.jsonl")
    if not train or not any(r["provenance"] == "ai" for r in train):
        raise SystemExit("no training pool with AI comments: run ko_build.py and ko_generate.py first")
    dev_cs = [r for r in dev if r["condition"] == "cs"]
    dev_mono = [r for r in dev if r["condition"] == "mono"]
    surprisals = {r["id"]: r["surprisals"] for r in read_jsonl(KO / "surprisal.jsonl")} if (KO / "surprisal.jsonl").exists() else {}
    if not surprisals:
        print("WARNING: no surprisals (scripts/ko_train_lm.py); G2 and G3's surprisal feature are empty", flush=True)
    scored = {"dev": dev}
    if args.final:
        scored["test"] = load("block_c_test.jsonl", "ai_block_c_test.jsonl")
    print(f"train {len(train)} ({sum(labels(train))} AI); dev cs {len(dev_cs)}, dev mono {len(dev_mono)}", flush=True)

    results = {}
    for name in RUN:
        featurizer = Featurizer(CONFIGS[name], surprisals).fit(train)
        X_train, X_dev = featurizer.transform(train), featurizer.transform(dev_cs)
        by_l2 = {}
        for l2 in L2_GRID:
            model = LogisticRegression(l2=l2, max_iter=500).fit(X_train, labels(train))
            by_l2[l2] = (auroc(model.predict_proba(X_dev).tolist(), [r["provenance"] for r in dev_cs]), model)
        l2 = max(by_l2, key=lambda k: by_l2[k][0])
        model = by_l2[l2][1]
        row = {"l2": l2, "dev_auroc_by_l2": {str(k): round(v[0], 4) for k, v in by_l2.items()},
               "dev_auroc_cs": round(by_l2[l2][0], 4),
               "dev_auroc_mono": round(auroc(model.predict_proba(featurizer.transform(dev_mono)).tolist(),
                                             [r["provenance"] for r in dev_mono]), 4)}
        if name.startswith("probe") and row["dev_auroc_cs"] > 0.6:
            row["alarm"] = "a shortcut alone separates human from AI on dev"
        results[name] = row
        print(f"  {name:<20} l2={l2:<8} dev AUROC cs {row['dev_auroc_cs']:.3f}  mono {row['dev_auroc_mono']:.3f}"
              + ("  ALARM" if "alarm" in row else ""), flush=True)
        if not name.startswith("probe"):
            path = OUT / "scores" / f"maxent_{name.replace('+', '_')}.jsonl"
            existing = {r["id"]: r["score"] for r in read_jsonl(path)} if path.exists() else {}
            for records in scored.values():
                existing.update(zip([r["id"] for r in records], model.predict_proba(featurizer.transform(records)).tolist()))
            write_jsonl([{"id": i, "score": s} for i, s in sorted(existing.items())], path)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "our_detector_dev.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("scores -> results/korean/scores/; evaluate with scripts/ko_evaluate.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
