"""Evaluate every detector on Block C (docs/korean_plan.md, step 6).

    python scripts/ko_evaluate.py --split dev
    python scripts/ko_evaluate.py --split test --final     # once, after every score is frozen

For every score file in results/korean/scores/ (off-the-shelf detectors and our maxent):

* AUROC on the code-switched and on the Korean-only comments (human against AI), with a 95%
  bootstrap interval that resamples whole groups (``csdetect.evaluation.stats.bootstrap_ci``);
  and per generator on the code-switched comments.
* At the threshold that flags 5% of the **dev** Korean-only human comments (set on dev, also for
  the test split): the share of human code-switched and Korean-only comments flagged (false
  positives: is a bilingual writer accused more often?) and the share of AI comments caught.

This answers Q1 for Korean-English (and Q3 for our detector). Texts without a score are left
out and their share reported. Writes results/korean/eval_<split>.json and .md.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from csdetect.evaluation.metrics import auroc, detection_scores, threshold_at_fpr  # noqa: E402
from csdetect.evaluation.stats import bootstrap_ci, paired_decision_test, paired_score_test  # noqa: E402
from csdetect.io import read_jsonl  # noqa: E402

KO = REPO_ROOT / "data" / "processed" / "ko"
OUT = REPO_ROOT / "results" / "korean"
SCORES = OUT / "scores"
CONFIG = json.loads((REPO_ROOT / "configs" / "korean.json").read_text(encoding="utf-8"))


def records_for(split: str) -> list[dict]:
    files = (f"block_c_{split}.jsonl", f"ai_block_c_{split}.jsonl")
    return [r for f in files if (KO / f).exists() for r in read_jsonl(KO / f)]


def group(r: dict) -> str:
    """verified_cs, matched_mono or latin_control for human comments; ai_cs or ai_mono for AI ones."""
    if r["provenance"] == "ai":
        return f"ai_{r['condition']}"
    g = r.get("meta", {}).get("ko_group")
    return g or ("verified_cs" if r["condition"] == "cs" else "matched_mono")


def scored(records: list[dict], scores: dict) -> list[dict]:
    return [{**r, "score": scores[r["id"]]} for r in records if scores.get(r["id"]) is not None]


def auc(records: list[dict]) -> float:
    return auroc([r["score"] for r in records], [r["provenance"] for r in records])


def safe(fn, *a):
    try:
        return round(fn(*a), 4)
    except ValueError:
        return None


def share_ci(flags: list[bool], n_boot: int) -> list[float] | None:
    if not flags:
        return None
    recs = [{"group_id": str(i), "f": f} for i, f in enumerate(flags)]
    lo, hi = bootstrap_ci(lambda rs: sum(r["f"] for r in rs) / len(rs), recs, n_resamples=n_boot)
    return [round(lo, 4), round(hi, 4)]


FORMAL = re.compile(r"(?:습니다|ㅂ니다|입니다|합니다|됩니다|니까)(?=[.!?~\s]|$)")


def formality(text: str) -> float:
    """Formal sentence endings per 100 characters: the shortcut the spot-check suggested
    (AI Korean comments read as too formal). A probe, not a detector."""
    return 100 * len(FORMAL.findall(text)) / max(len(text), 1)


def evaluate(name: str, scores: dict, dev: list[dict], target: list[dict], n_boot: int) -> dict:
    """Detection (AUROC, human against AI, per condition) and false accusations (share of each
    human group flagged at the threshold that flags 5% of the dev Korean-only human comments)."""
    dev_s, tgt = scored(dev, scores), scored(target, scores)
    mono_dev = [r["score"] for r in dev_s if group(r) == "matched_mono"]
    threshold = threshold_at_fpr(mono_dev, CONFIG["threshold_fpr"]) if mono_dev else None
    row = {"coverage": round(len(tgt) / len(target), 4) if target else None, "threshold": threshold}
    by = {g: [r for r in tgt if group(r) == g] for g in
          ("verified_cs", "matched_mono", "latin_control", "ai_cs", "ai_mono")}
    for cond, human in (("cs", "verified_cs"), ("mono", "matched_mono")):
        part = by[human] + by[f"ai_{cond}"]
        row[f"auroc_{cond}"] = safe(auc, part)
        lo, hi = bootstrap_ci(auc, part, n_resamples=n_boot) if part else (None, None)
        row[f"auroc_{cond}_ci"] = [round(lo, 4), round(hi, 4)] if lo is not None and lo == lo else None
    if threshold is not None:
        for g in ("verified_cs", "matched_mono", "latin_control", "ai_cs", "ai_mono"):
            flags = [r["score"] >= threshold for r in by[g]]
            key = {"verified_cs": "human_flagged_cs", "matched_mono": "human_flagged_mono",
                   "latin_control": "human_flagged_latin", "ai_cs": "ai_caught_cs", "ai_mono": "ai_caught_mono"}[g]
            row[key] = round(sum(flags) / len(flags), 4) if flags else None
            if g in ("verified_cs", "matched_mono", "latin_control"):
                row[key + "_ci"] = share_ci(flags, n_boot)
        # pair by pair: each verified code-switched comment against its matched Korean-only comment
        mono_of = {r["meta"]["matched_to"]: r for r in by["matched_mono"] if r.get("meta", {}).get("matched_to")}
        pairs = [(r, mono_of[r["id"]]) for r in by["verified_cs"] if r["id"] in mono_of]
        if pairs:
            dec = paired_decision_test([a["score"] >= threshold for a, _ in pairs],
                                       [b["score"] >= threshold for _, b in pairs])
            sc = paired_score_test([a["score"] for a, _ in pairs], [b["score"] for _, b in pairs])
            row["paired_flags"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in dec.items()}
            row["paired_scores"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in sc.items()}
    cs = by["verified_cs"] + by["ai_cs"]
    row["auroc_cs_by_generator"] = {
        g: safe(auc, [r for r in cs if r["provenance"] == "human" or r["meta"]["model"] == g])
        for g in sorted({r["meta"]["model"] for r in by["ai_cs"]})
    }
    return row


def markdown(results: dict, split: str) -> str:
    def pct(v):
        return "" if v is None else f"{100 * v:.1f}%"

    def pci(r, key):
        v, ci = r.get(key), r.get(key + "_ci")
        return pct(v) + (f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]" if v is not None and ci else "")

    lines = [f"# Block C (Korean-English), {split} split", "",
             "Threshold: flags 5% of the dev Korean-only human comments. Human groups: verified code-switched (cs), "
             "matched Korean-only (mono), Latin letters without real English (latin). 95% bootstrap intervals.", "",
             "| detector | AUROC cs | AUROC mono | human cs flagged | human mono flagged | human latin flagged | "
             "paired cs - mono (McNemar p) | AI cs caught |",
             "|---|---|---|---|---|---|---|---|"]
    for name, r in sorted(results.items(), key=lambda kv: -(kv[1].get("auroc_cs") or 0)):
        ci = r.get("auroc_cs_ci")
        cs = f"{r['auroc_cs']:.3f}" + (f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "") if r.get("auroc_cs") is not None else ""
        mono = f"{r['auroc_mono']:.3f}" if r.get("auroc_mono") is not None else ""
        pf = r.get("paired_flags")
        paired = f"{100 * pf['rate_difference']:+.1f} pts (p={pf['p_value']:.3g})" if pf else ""
        lines.append(f"| {name} | {cs} | {mono} | {pci(r, 'human_flagged_cs')} | {pci(r, 'human_flagged_mono')} | "
                     f"{pci(r, 'human_flagged_latin')} | {paired} | {pct(r.get('ai_caught_cs'))} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--final", action="store_true", help="required for the test split")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args(argv)
    if args.split == "test" and not args.final:
        raise SystemExit("the test split is evaluated once, in the final run: pass --final")
    dev = records_for("dev")
    target = dev if args.split == "dev" else records_for("test")
    if not target:
        raise SystemExit(f"no Block C records for split {args.split}")
    results = {}
    for path in sorted(SCORES.glob("*.jsonl")):
        scores = {r["id"]: r["score"] for r in read_jsonl(path)}
        results[path.stem] = evaluate(path.stem, scores, dev, target, args.bootstrap)
        print(f"  {path.stem:<28} AUROC cs {results[path.stem]['auroc_cs']}  mono {results[path.stem]['auroc_mono']}",
              flush=True)
    if args.split == "dev":
        # shortcut probe (dev only; an AUROC above 0.6 is an alarm): formality alone
        probe = {r["id"]: formality(r["text"]) for r in dev}
        results["probe_formality"] = evaluate("probe_formality", probe, dev, target, args.bootstrap)
        print(f"  probe_formality              AUROC cs {results['probe_formality']['auroc_cs']}  "
              f"mono {results['probe_formality']['auroc_mono']}", flush=True)
    (OUT / f"eval_{args.split}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (OUT / f"eval_{args.split}.md").write_text(markdown(results, args.split), encoding="utf-8")
    print(f"-> results/korean/eval_{args.split}.json and .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
