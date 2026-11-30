"""Score every record of a split with the off-the-shelf detectors (HANDOVER.md, step 7).

    python scripts/score_detectors.py --split dev                     # all detectors
    python scripts/score_detectors.py --split dev --only zero_shot --scoring qwen25
    python scripts/score_detectors.py --split test --final            # the one final run

Detectors see only ``csdetect.schema.detector_input(record)["text"]``. Scores
go to results/scores/<detector>.jsonl as {"id", "score"} (higher = more
AI-like, null = no score); a run adds to the file and replaces the scores
of the ids it scored. Zero-shot detectors are named <score>_<scoring pair>,
e.g. fast_detectgpt_qwen25.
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
from csdetect.offtheshelf import classifiers, zero_shot  # noqa: E402
from csdetect.schema import detector_input  # noqa: E402

PROCESSED = REPO_ROOT / "data" / "processed"
SCORES = REPO_ROOT / "results" / "scores"
LOCAL = REPO_ROOT / "models" / "hf"

SCORING_PAIRS = {
    "qwen25": ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct"),
    "ernie45": ("baidu/ERNIE-4.5-0.3B-Base-PT", "baidu/ERNIE-4.5-0.3B-PT"),
}


def local_or_hub(repo: str) -> str:
    path = LOCAL / repo
    return str(path) if (path / "config.json").exists() else repo


def records_for(split: str) -> list[dict]:
    records = []
    for prefix in ("block", "ai_block"):
        for block in ("a", "b"):
            path = PROCESSED / f"{prefix}_{block}_{split}.jsonl"
            if path.exists():
                records += read_jsonl(path)
    return records


def save(name: str, ids: list[str], scores: list, meta: dict, split: str,
         provenance: list[str] | None = None) -> None:
    """Add the scores to results/scores/<name>.jsonl, and the run's details to
    results/scores/meta.json under the detector and the split, with how many texts got a
    score. With ``provenance`` (dev only), also record the direction check: AI texts must
    get the higher mean score (HANDOVER.md, step 7)."""
    n_scored = sum(s is not None for s in scores)
    meta = {**meta, "texts": len(scores), "scored": n_scored}
    if provenance is not None:
        check = classifiers.check_direction(scores, provenance)
        meta["direction_check_dev"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in check.items()}
        if not check["direction_ok"]:
            print(f"  WARNING: {name}: human texts score higher on average than AI texts", flush=True)
    path = SCORES / f"{name}.jsonl"
    existing = {r["id"]: r["score"] for r in read_jsonl(path)} if path.exists() else {}
    existing.update(zip(ids, scores))
    write_jsonl([{"id": i, "score": s} for i, s in sorted(existing.items())], path)
    meta_path = SCORES / "meta.json"
    all_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    all_meta.setdefault(name, {})[split] = meta
    meta_path.write_text(json.dumps(all_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  {name}: {n_scored}/{len(scores)} scored -> {path.name}", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("train", "dev", "test"), required=True)
    parser.add_argument("--final", action="store_true", help="required for the test split")
    parser.add_argument("--only", choices=("zero_shot", "classifiers"))
    parser.add_argument("--scoring", nargs="*", default=list(SCORING_PAIRS))
    parser.add_argument("--classifiers", nargs="*", default=["hc3_roberta_zh", "aigc_short_zh", "desklib_en"])
    args = parser.parse_args(argv)
    if args.split == "test" and not args.final:
        raise SystemExit("the test split is scored only in the final run: pass --final")
    records = records_for(args.split)
    if not records:
        raise SystemExit(f"no records for split {args.split}")
    ids = [r["id"] for r in records]
    texts = [detector_input(r)["text"] for r in records]
    # Only to check each score's direction after scoring; detectors never see it.
    provenance = [r["provenance"] for r in records] if args.split == "dev" else None
    print(f"{len(texts)} texts in split {args.split}", flush=True)
    stamp = time.strftime("%Y-%m-%d")

    if args.only in (None, "zero_shot"):
        for key in args.scoring:
            base, instruct = (local_or_hub(m) for m in SCORING_PAIRS[key])
            t = time.time()
            scores = zero_shot.likelihood_scores(texts, model_id=base)
            for name, values in scores.items():
                save(f"{name}_{key}", ids, values, {"scoring_model": SCORING_PAIRS[key][0], "date": stamp}, args.split,
                     provenance)
            values = zero_shot.binoculars_scores(texts, first_model=base, second_model=instruct)
            save(f"binoculars_{key}", ids, values,
                 {"observer": SCORING_PAIRS[key][0], "performer": SCORING_PAIRS[key][1], "date": stamp}, args.split,
                 provenance)
            zero_shot.unload_all()
            print(f"  {key}: {time.time() - t:.0f}s", flush=True)

    if args.only in (None, "classifiers"):
        for key in args.classifiers:
            t = time.time()
            values = classifiers.classifier_scores(texts, key)
            save(key, ids, values, {"model": classifiers.MODELS[key], "date": stamp}, args.split, provenance)
            print(f"  {key}: {time.time() - t:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
