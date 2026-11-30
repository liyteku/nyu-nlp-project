"""Evaluate every scored detector (HANDOVER.md, step 9; docs/research_plan.md, section 9).

    python scripts/evaluate.py --split dev
    python scripts/evaluate.py --split test --final     # the one final run

Reads the records of the split from data/processed/ and every score file in
results/scores/, and writes results/tables/<split>_block_a.json,
<split>_block_b.json and <split>_summary.md.

Thresholds always come from the dev split: the score that flags 5% of the
dev human posts (``threshold_at_fpr``). On the dev split the false-positive
rate at that threshold is about 5% by construction; on the test split it is
measured.

Block A (Q1): per condition (code-switched, monolingual), human originals
against the AI topic texts of the main generators: AUROC with a bootstrap
interval over groups, recall / F1 / FPR at the condition's own threshold,
and threshold transfer (the threshold of the monolingual dev human posts
applied to the code-switched posts). Breakdowns by generator, source,
code-switching level and length band; on the test split also the held-out
generator.

Block B (Q2): for each detector, human pairs (original against its human
translation) and AI pairs (topic sentence against its Chinese-only
rewrite): Wilcoxon signed-rank test on the score differences, McNemar's
exact test on the decisions at the threshold of the dev human Chinese-only
sentences, effect sizes, and Holm correction over detectors, separately
for human and AI pairs. The control sentences check the translations.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from csdetect.evaluation.metrics import auroc, coverage, detection_scores, threshold_at_fpr  # noqa: E402
from csdetect.evaluation.stats import bootstrap_ci, holm, paired_decision_test, paired_score_test  # noqa: E402
from csdetect.io import read_jsonl  # noqa: E402

PROCESSED = REPO_ROOT / "data" / "processed"
SCORES = REPO_ROOT / "results" / "scores"
TABLES = REPO_ROOT / "results" / "tables"
FPR = 0.05
LENGTH_BANDS = ((15, 30), (31, 60), (61, 200))
LENGTH_MATCH = (0.8, 1.25)  # AI length / human length for the length-matched check


def load_split(split: str) -> list[dict]:
    records = []
    for prefix in ("block", "ai_block"):
        for block in ("a", "b"):
            path = PROCESSED / f"{prefix}_{block}_{split}.jsonl"
            if path.exists():
                records += read_jsonl(path)
    return records


def load_scores() -> dict[str, dict[str, float | None]]:
    out = {}
    for path in sorted(SCORES.glob("*.jsonl")):
        out[path.stem] = {r["id"]: r["score"] for r in read_jsonl(path)}
    return out


def generator_of(record: dict) -> str:
    return record.get("meta", {}).get("model") if record["provenance"] == "ai" else "human"


def auroc_with_ci(records, scores, n_resamples=1000):
    pairs = [(r, scores.get(r["id"])) for r in records]
    pairs = [(r, s) for r, s in pairs if s is not None]
    if not pairs or len({r["provenance"] for r, _ in pairs}) < 2:
        return None
    value = auroc([s for _, s in pairs], [r["provenance"] for r, _ in pairs])
    lo, hi = bootstrap_ci(
        lambda rs: auroc([scores[r["id"]] for r in rs], [r["provenance"] for r in rs]),
        [r for r, _ in pairs], n_resamples=n_resamples, seed=0,
    )
    return {"auroc": round(value, 4), "ci": [round(lo, 4), round(hi, 4)], "n": len(pairs)}


def at_threshold(records, scores, threshold):
    pairs = [(r, scores.get(r["id"])) for r in records if scores.get(r["id"]) is not None]
    if not pairs:
        return None
    d = detection_scores([s for _, s in pairs], [r["provenance"] for r, _ in pairs], threshold)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def auroc_difference(cs, mono, scores, n_resamples=1000, seed=0):
    """AUROC on code-switched posts minus AUROC on Chinese-only posts (Q1), with a bootstrap
    interval that resamples whole groups within each condition (the two share no group)."""
    def groups_of(records):
        groups = defaultdict(list)
        for r in records:
            if scores.get(r["id"]) is not None:
                groups[r["group_id"]].append(r)
        return groups

    def value(rc, rm):
        return (auroc([scores[r["id"]] for r in rc], [r["provenance"] for r in rc])
                - auroc([scores[r["id"]] for r in rm], [r["provenance"] for r in rm]))

    gc, gm = groups_of(cs), groups_of(mono)
    try:
        point = value([r for g in gc.values() for r in g], [r for g in gm.values() for r in g])
    except ValueError:
        return None
    rng = random.Random(seed)
    ids_c, ids_m = sorted(gc), sorted(gm)
    values = []
    for _ in range(n_resamples):
        rc = [r for i in rng.choices(ids_c, k=len(ids_c)) for r in gc[i]]
        rm = [r for i in rng.choices(ids_m, k=len(ids_m)) for r in gm[i]]
        try:
            values.append(value(rc, rm))
        except ValueError:
            continue
    lo, hi = np.quantile(values, [0.025, 0.975])
    return {"difference": round(point, 4), "ci": [round(float(lo), 4), round(float(hi), 4)]}


def length_matched(records, orig_length):
    """The AI texts 0.8 to 1.25 times as long as their group's human post, with those human posts."""
    def ok(r):
        return LENGTH_MATCH[0] <= len(r["text"]) / orig_length[r["group_id"]] <= LENGTH_MATCH[1]
    kept = {r["group_id"] for r in records if r["provenance"] == "ai" and ok(r)}
    return [r for r in records if r["group_id"] in kept and (r["provenance"] == "human" or ok(r))]


def length_match_shares(records, held_out_name):
    """Per main generator and condition: the share of its Block A AI texts that are length-matched."""
    orig_length = {r["id"]: len(r["text"]) for r in records if r["block"] == "A" and r["version"] == "original"}
    ai = [r for r in records if r["block"] == "A" and r["version"] == "topic" and generator_of(r) != held_out_name]
    out = {}
    for g in sorted({generator_of(r) for r in ai}):
        for cond in ("cs", "mono"):
            texts = [r for r in ai if generator_of(r) == g and r["condition"] == cond]
            if texts:
                ratios = [len(r["text"]) / orig_length[r["group_id"]] for r in texts]
                out[f"{g}/{cond}"] = {
                    "texts": len(texts), "mean_length_ratio": round(float(np.mean(ratios)), 4),
                    "share_matched": round(sum(LENGTH_MATCH[0] <= x <= LENGTH_MATCH[1] for x in ratios) / len(texts), 4)}
    return out


def block_a(records, dev_records, scores_by_detector, held_out_name):
    orig = [r for r in records if r["block"] == "A" and r["version"] == "original"]
    main_ai = [r for r in records if r["block"] == "A" and r["version"] == "topic"
               and generator_of(r) != held_out_name]
    held = [r for r in records if r["block"] == "A" and generator_of(r) == held_out_name]
    dev_human = [r for r in dev_records if r["block"] == "A" and r["provenance"] == "human"]
    orig_length = {r["id"]: len(r["text"]) for r in orig}
    results = {}
    for name, scores in scores_by_detector.items():
        res = {"coverage": {}}
        thresholds = {}
        for cond in ("cs", "mono"):
            dev_h = [scores[r["id"]] for r in dev_human if r["condition"] == cond and scores.get(r["id"]) is not None]
            thresholds[cond] = threshold_at_fpr(dev_h, FPR) if dev_h else None
        for cond in ("cs", "mono"):
            subset = [r for r in orig + main_ai if r["condition"] == cond]
            if not subset:
                continue
            res["coverage"][cond] = round(coverage([scores.get(r["id"]) for r in subset]), 4)
            entry = auroc_with_ci(subset, scores)
            if entry is None:
                continue
            if thresholds[cond] is not None:
                entry["at_own_threshold"] = at_threshold(subset, scores, thresholds[cond])
            entry["by_generator"] = {
                g: auroc_with_ci([r for r in subset if r["provenance"] == "human" or generator_of(r) == g], scores, 200)
                for g in sorted({generator_of(r) for r in subset if r["provenance"] == "ai"})
            }
            entry["by_source"] = {
                s: auroc_with_ci([r for r in subset if r["source"] == s], scores, 200)
                for s in sorted({r["source"] for r in subset})
            }
            entry["by_length"] = {  # by the length of the group's human post
                f"{lo}-{hi}": auroc_with_ci([r for r in subset if lo <= orig_length.get(r["group_id"], 0) <= hi],
                                            scores, 200)
                for lo, hi in LENGTH_BANDS
            }
            # Robustness: only groups whose AI text has about the human post's length.
            matched = length_matched(subset, orig_length)
            entry["length_matched"] = auroc_with_ci(matched, scores, 200)
            if entry["length_matched"]:
                n_ai_groups = len({r["group_id"] for r in subset if r["provenance"] == "ai"})
                entry["length_matched"]["groups_kept"] = round(len({r["group_id"] for r in matched}) / max(1, n_ai_groups), 4)
            if cond == "cs":
                levels = {r["id"]: r.get("cs_level") for r in orig}
                entry["by_cs_level"] = {
                    f"level{lvl}": auroc_with_ci([r for r in subset if levels.get(r["group_id"]) == lvl], scores, 200)
                    for lvl in (1, 2)
                }
            res[cond] = entry
        if "cs" in res and "mono" in res:
            # Per generator too: the two conditions need not have the same mix of generators.
            generators = sorted({generator_of(r) for r in main_ai})
            diff = {}
            for g in ["all", *generators]:
                keep = [r for r in orig + main_ai if r["provenance"] == "human" or g == "all" or generator_of(r) == g]
                keep_cs = [r for r in keep if r["condition"] == "cs"]
                keep_mono = [r for r in keep if r["condition"] == "mono"]
                diff[g] = auroc_difference(keep_cs, keep_mono, scores, n_resamples=1000 if g == "all" else 500)
                diff[f"{g}/length_matched"] = auroc_difference(length_matched(keep_cs, orig_length),
                                                               length_matched(keep_mono, orig_length), scores,
                                                               n_resamples=500)
            per_generator = [diff[g]["difference"] for g in generators if diff.get(g)]
            if len(per_generator) > 1:
                diff["mean_over_generators"] = round(float(np.mean(per_generator)), 4)
            res["cs_minus_mono"] = diff
        if thresholds.get("mono") is not None:
            cs_subset = [r for r in orig + main_ai if r["condition"] == "cs"]
            res["transfer_mono_threshold_to_cs"] = at_threshold(cs_subset, scores, thresholds["mono"])
        if held:
            subset = [r for r in orig if r["condition"] == "cs"] + held
            res["held_out_generator"] = auroc_with_ci(subset, scores, 200)
        results[name] = res
    return results


def _round(key, value):
    """Four decimals, but p-values to three significant digits, so that small ones do not become 0."""
    if not isinstance(value, float):
        return value
    return float(f"{value:.3g}") if key.startswith("p_") else round(value, 4)


def block_b(records, dev_records, scores_by_detector):
    groups = defaultdict(dict)
    for r in records:
        if r["block"] == "B":
            groups[r["group_id"]][r["version"]] = r
    dev_mono_human = [r for r in dev_records if r["block"] == "B" and r["provenance"] == "human" and r["condition"] == "mono"]
    results = {}
    for name, scores in scores_by_detector.items():
        def pair(a, b):
            out = [(scores.get(g[a]["id"]), scores.get(g[b]["id"])) for g in groups.values() if a in g and b in g]
            return [(x, y) for x, y in out if x is not None and y is not None]
        dev_scores = [scores[r["id"]] for r in dev_mono_human if scores.get(r["id"]) is not None]
        if not dev_scores:
            continue
        threshold = threshold_at_fpr(dev_scores, FPR)
        res = {"threshold": threshold}
        for label, (a, b) in {"human_original_vs_translation": ("original", "translation"),
                              "human_original_vs_control": ("original", "control"),
                              "human_translation_vs_control": ("translation", "control"),
                              "ai_topic_vs_mono_rewrite": ("topic", "mono_rewrite")}.items():
            pairs = pair(a, b)
            if len(pairs) < 5:
                continue
            x, y = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
            test = paired_score_test(x, y)
            decisions = paired_decision_test(x >= threshold, y >= threshold)
            res[label] = {"scores": {k: _round(k, v) for k, v in test.items()},
                          "decisions": {k: _round(k, v) for k, v in decisions.items()},
                          "median_a": round(float(np.median(x)), 4), "median_b": round(float(np.median(y)), 4)}
            if a == "topic":  # the generators code-switch differently, so the AI pairs also per generator
                by_generator = {}
                for gen in sorted({g["topic"]["meta"]["model"] for g in groups.values() if "topic" in g}):
                    sub = [(scores.get(g["topic"]["id"]), scores.get(g["mono_rewrite"]["id"])) for g in groups.values()
                           if "topic" in g and "mono_rewrite" in g and g["topic"]["meta"]["model"] == gen]
                    sub = [(p, q) for p, q in sub if p is not None and q is not None]
                    if len(sub) >= 5:
                        t = paired_score_test(np.array([p for p, _ in sub]), np.array([q for _, q in sub]))
                        by_generator[gen] = {k: _round(k, v) for k, v in t.items()}
                res[label]["by_generator"] = by_generator
        results[name] = res
    for label in ("human_original_vs_translation", "ai_topic_vs_mono_rewrite"):
        names = [n for n in results if label in results[n]]
        for kind in ("scores", "decisions"):
            adjusted = holm([results[n][label][kind]["p_value"] for n in names])
            for n, p in zip(names, adjusted):
                results[n][label][kind]["p_holm"] = float(f"{p:.3g}")
    return results


def summary_markdown(split, a, b) -> str:
    lines = [f"# Results on the {split} split", "",
             "AUROC with 95% bootstrap intervals over groups; FPR/recall at the threshold that flags 5% of the "
             "dev human posts of the same condition; transfer = the monolingual threshold applied to code-switched posts.",
             "", "## Block A (Q1)", "",
             "| detector | AUROC cs | AUROC mono | recall cs | FPR cs | transfer FPR cs | transfer recall cs |",
             "|---|---|---|---|---|---|---|"]
    for name, res in sorted(a.items()):
        cs, mono, tr = res.get("cs") or {}, res.get("mono") or {}, res.get("transfer_mono_threshold_to_cs") or {}
        own = cs.get("at_own_threshold") or {}

        def fmt(e):
            return f"{e['auroc']:.3f} [{e['ci'][0]:.3f}, {e['ci'][1]:.3f}]" if e and "auroc" in e else "-"
        lines.append(f"| {name} | {fmt(cs)} | {fmt(mono)} | {own.get('recall', '-')} | {own.get('fpr', '-')} | "
                     f"{tr.get('fpr', '-')} | {tr.get('recall', '-')} |")
    lines += ["", "## Block B (Q2): code-switched minus Chinese-only, same content", "",
              "| detector | human: median diff | p (Holm) | FPR cs / mono | AI: median diff | p (Holm) | recall cs / mono |",
              "|---|---|---|---|---|---|---|"]
    for name, res in sorted(b.items()):
        h, ai = res.get("human_original_vs_translation"), res.get("ai_topic_vs_mono_rewrite")

        def cells(e):
            if not e:
                return "-", "-", "-"
            return (f"{e['scores']['median_difference']:+.3f}", f"{e['scores'].get('p_holm', e['scores']['p_value']):.3g}",
                    f"{e['decisions']['rate_cs']:.3f} / {e['decisions']['rate_mono']:.3f}")
        lines.append(f"| {name} | " + " | ".join(cells(h)) + " | " + " | ".join(cells(ai)) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--held-out", default=json.loads((REPO_ROOT / "configs" / "generation.json").read_text(
        encoding="utf-8"))["held_out"], help="the held-out generator (default: from configs/generation.json)")
    args = parser.parse_args(argv)
    if args.split == "test" and not args.final:
        raise SystemExit("the test split is evaluated only in the final run: pass --final")
    records, dev_records = load_split(args.split), load_split("dev")
    scores = load_scores()
    a = block_a(records, dev_records, scores, args.held_out)
    b = block_b(records, dev_records, scores)
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"{args.split}_block_a.json").write_text(json.dumps(a, indent=2), encoding="utf-8")
    (TABLES / f"{args.split}_block_b.json").write_text(json.dumps(b, indent=2), encoding="utf-8")
    (TABLES / f"{args.split}_length_match.json").write_text(
        json.dumps(length_match_shares(records, args.held_out), indent=2), encoding="utf-8")
    md = summary_markdown(args.split, a, b)
    (TABLES / f"{args.split}_summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
