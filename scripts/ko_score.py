"""Score Block C with the off-the-shelf detectors (docs/korean_plan.md, step 5). CUDA, Apple MPS or CPU.

    python scripts/ko_score.py --split dev
    python scripts/ko_score.py --split dev --only zero_shot
    python scripts/ko_score.py --split test --final      # the one final run
    python scripts/ko_score.py --split dev --device mps  # on an Apple-silicon Mac (default: cuda, else mps, else cpu)

The same detector code as the Chinese blocks (``csdetect.offtheshelf``), on Korean comments:

* zero-shot (log-likelihood, log-rank, entropy, LRR, Fast-DetectGPT, Binoculars) with Qwen2.5-1.5B
  and its Instruct model, which were trained on many languages, Korean among them. ERNIE-4.5 is
  left out: it was trained for Chinese and English.
* classifiers: none was trained for Korean. The Chinese ones (AIGC short, HC3) and the English
  one (desklib) are run as "wrong language" baselines; XDAC (Korean comments) is added with
  ``--classifiers ... xdac_ko`` once its access request is granted.

Detectors see only ``detector_input(record)["text"]``. Scores go to results/korean/scores/
<detector>.jsonl as {"id", "score"} (higher = more AI-like, null = no score), and each run's
details to results/korean/scores/meta.json, separate from the Chinese results/scores/.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from csdetect.io import read_jsonl, write_jsonl  # noqa: E402
from csdetect.offtheshelf import classifiers, zero_shot  # noqa: E402
from csdetect.schema import detector_input  # noqa: E402

KO = REPO_ROOT / "data" / "processed" / "ko"
SCORES = REPO_ROOT / "results" / "korean" / "scores"
LOCAL = REPO_ROOT / "models" / "hf"
SCORING_PAIRS = {"qwen25": ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct")}
DEFAULT_CLASSIFIERS = ["aigc_short_zh", "hc3_roberta_zh", "desklib_en"]


def local_or_hub(repo: str) -> str:
    path = LOCAL / repo
    return str(path) if (path / "config.json").exists() else repo


def records_for(split: str) -> list[dict]:
    files = (f"block_c_{split}.jsonl", f"ai_block_c_{split}.jsonl")
    return [r for f in files if (KO / f).exists() for r in read_jsonl(KO / f)]


def save(name: str, ids: list[str], scores: list, meta: dict, split: str, provenance: list[str] | None) -> None:
    meta = {**meta, "texts": len(scores), "scored": sum(s is not None for s in scores)}
    if provenance is not None:  # dev only: AI texts must get the higher mean score
        check = classifiers.check_direction(scores, provenance)
        meta["direction_check_dev"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in check.items()}
        if not check["direction_ok"]:
            print(f"  WARNING: {name}: human comments score higher on average than AI comments", flush=True)
    SCORES.mkdir(parents=True, exist_ok=True)
    path = SCORES / f"{name}.jsonl"
    existing = {r["id"]: r["score"] for r in read_jsonl(path)} if path.exists() else {}
    existing.update(zip(ids, scores))
    write_jsonl([{"id": i, "score": s} for i, s in sorted(existing.items())], path)
    meta_path = SCORES / "meta.json"
    all_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    all_meta.setdefault(name, {})[split] = meta
    meta_path.write_text(json.dumps(all_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  {name}: {meta['scored']}/{len(scores)} scored", flush=True)


def default_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--final", action="store_true", help="required for the test split")
    parser.add_argument("--only", choices=("zero_shot", "classifiers"))
    parser.add_argument("--classifiers", nargs="*", default=DEFAULT_CLASSIFIERS)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default=None)
    args = parser.parse_args(argv)
    device = args.device or default_device()
    # the shared zero-shot code loads models onto "cuda"; point it at this device without changing it
    zero_shot.load = functools.partial(zero_shot.load.__wrapped__ if hasattr(zero_shot.load, "__wrapped__")
                                       else zero_shot.load, device=device)
    if args.split == "test" and not args.final:
        raise SystemExit("the test split is scored only in the final run: pass --final")
    records = records_for(args.split)
    if not records:
        raise SystemExit(f"no Block C records for split {args.split}")
    ids = [r["id"] for r in records]
    texts = [detector_input(r)["text"] for r in records]
    provenance = [r["provenance"] for r in records] if args.split == "dev" else None  # only for the direction check
    stamp = time.strftime("%Y-%m-%d")
    print(f"{len(texts)} comments in split {args.split}, on {device}", flush=True)
    if args.only in (None, "zero_shot"):
        for key, (base_id, instruct_id) in SCORING_PAIRS.items():
            base, instruct = local_or_hub(base_id), local_or_hub(instruct_id)
            for name, values in zero_shot.likelihood_scores(texts, model_id=base).items():
                save(f"{name}_{key}", ids, values, {"scoring_model": base_id, "date": stamp, "device": device}, args.split, provenance)
            values = zero_shot.binoculars_scores(texts, first_model=base, second_model=instruct)
            save(f"binoculars_{key}", ids, values, {"observer": base_id, "performer": instruct_id, "date": stamp,
                                                                "device": device},
                 args.split, provenance)
            zero_shot.unload_all()
    if args.only in (None, "classifiers"):
        for key in args.classifiers:
            values = classifiers.classifier_scores(texts, key, device=device)
            save(key, ids, values, {"model": classifiers.MODELS[key], "date": stamp, "device": device},
                 args.split, provenance)
    return 0


if __name__ == "__main__":
    sys.exit(main())
