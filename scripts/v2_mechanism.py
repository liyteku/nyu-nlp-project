"""Why code-switching moves the zero-shot detectors (the paper's Q1 and Q2): how surprising the
English tokens of code-switched posts are to their scoring model, on the dev split only.

For every code-switched dev text of the three platforms that have code-switched posts (Weibo,
Reddit, Xiaohongshu), human and AI, Qwen2.5-1.5B, the scoring model of Fast-DetectGPT and
Binoculars, gives every token its log-probability (csdetect/offtheshelf/token_stats.py, the same
forward pass as the detectors). Reported: the share of scored tokens that contain a Latin letter,
the mean surprisal (-log q, nats) of those tokens and of the others, and each text's mean surprisal
over all its tokens and over its tokens without a Latin letter, averaged over the texts. Nothing is
fitted or chosen; the test sets are not read.

    python scripts/v2_mechanism.py      # -> results/v2/dev_mechanism.json (GPU)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import v2_lab as L  # noqa: E402

PLATFORMS = ("weibo", "reddit", "xhs")
MODEL = "Qwen/Qwen2.5-1.5B"
OUT = L.RESULTS / "dev_mechanism.json"


def summarize(stats: list[dict | None]) -> dict:
    latin, other, text_all, text_zh = [], [], [], []
    for s in stats:
        if not s:
            continue
        surprisal = -np.asarray(s["logp"], dtype=float)
        is_latin = np.asarray(s["latin"], dtype=bool)
        latin += surprisal[is_latin].tolist()
        other += surprisal[~is_latin].tolist()
        text_all.append(surprisal.mean())
        if (~is_latin).sum() >= 2:
            text_zh.append(surprisal[~is_latin].mean())
    n_tokens = len(latin) + len(other)
    return {"texts": len(text_all), "tokens": n_tokens, "latin_share": len(latin) / n_tokens if n_tokens else None,
            "mean_surprisal_latin": float(np.mean(latin)) if latin else None,
            "mean_surprisal_other": float(np.mean(other)) if other else None,
            "text_mean_surprisal_all": float(np.mean(text_all)) if text_all else None,
            "text_mean_surprisal_without_latin": float(np.mean(text_zh)) if text_zh else None}


def main() -> int:
    from csdetect.offtheshelf import token_stats as ts
    from csdetect.offtheshelf import zero_shot as zs

    model = str(L.HF / MODEL) if (L.HF / MODEL / "config.json").exists() else MODEL
    dev = [r for r in L.load("dev") if L.platform(r) in PLATFORMS and r.get("condition") == "cs"]
    t0 = time.time()
    stats = ts.token_stats([r["text"] for r in dev], model)
    zs.unload_all()
    out = {"model": MODEL, "split": "dev", "date": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - t0)}
    for who in ("human", "ai"):
        keep = [s for r, s in zip(dev, stats) if r["provenance"] == who]
        out[who] = summarize(keep)
        out[who]["by_platform"] = {p: summarize([s for r, s in zip(dev, stats)
                                                 if r["provenance"] == who and L.platform(r) == p]) for p in PLATFORMS}
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k in ("human", "ai")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
