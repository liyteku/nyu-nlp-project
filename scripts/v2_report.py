"""Tables of the v2 results (results/v2/*.json, written by scripts/v2_lab.py) as Markdown, for the
team and the slides.

    python scripts/v2_report.py          # -> results/v2/summary.md
    python scripts/v2_report.py --data   # -> results/v2/data.md (texts per platform, split, family; generation)
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results" / "v2"
VARIANTS = ("balanced", "balanced_ls", "deepseek_only", "balanced_aug", "balanced_large", "balanced_large_aug", "ens_ft")
MAXENT = ("maxent", "maxent_G1", "maxent_G1_G2", "maxent_G3")
PROBES = ("probe_length", "probe_format", "probe_english_share")
BASELINES = ("aigc_short_zh", "hc3_roberta_zh", "fast_detectgpt", "binoculars")
NAMES = {"balanced": "v2 balanced", "balanced_ls": "v2 balanced + label smoothing", "deepseek_only": "v2 DeepSeek only",
         "balanced_aug": "v2 balanced + punctuation dropout", "balanced_large": "v2 balanced, more data",
         "balanced_large_aug": "v2 balanced, more data + punctuation dropout", "ens_ft": "v2 ensemble of the six",
         "maxent": "maxent: n-grams + trigram LM + code-switching", "maxent_G1": "maxent: n-grams only",
         "maxent_G1_G2": "maxent: n-grams + trigram LM", "maxent_G3": "maxent: code-switching features only",
         "probe_length": "probe: length only", "probe_format": "probe: format only",
         "probe_english_share": "probe: share of English only",
         "aigc_short_zh": "AIGC detector (released)", "hc3_roberta_zh": "HC3 RoBERTa (released)",
         "fast_detectgpt": "Fast-DetectGPT (Qwen2.5-1.5B)", "binoculars": "Binoculars (Qwen2.5-1.5B)"}
PLATFORMS = ("weibo", "reddit", "xhs", "lccc")


def f(x, pct=False) -> str:
    if x is None:
        return "–"
    return f"{100 * x:.1f}" if pct else f"{x:.3f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def load(name: str):
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def data_report() -> tuple[str, dict]:
    """results/v2/data.md, and the same counts as a dict (results/v2/data.json, which
    scripts/paper_numbers.py reads, so that the paper's numbers need no data)."""
    import numpy as np

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import v2_lab as L

    rs = L.load()
    V2 = L.V2
    plats = ("weibo", "reddit", "xhs", "lccc", "douban", "forum", "attack", "cred")
    c = Counter((L.platform(r), r["split"], r["provenance"]) for r in rs)
    rows = [[p, *[str(c[(p, s, prov)]) for s in ("train", "dev", "test") for prov in ("human", "ai")]] for p in plats]
    data = {"texts": {p: {f"{s}/{prov}": c[(p, s, prov)] for s in ("train", "dev", "test") for prov in ("human", "ai")}
                      for p in plats},
            "median_chars": {p: float(np.median([len(r["text"]) for r in rs if L.platform(r) == p]))
                             for p in plats if any(L.platform(r) == p for r in rs)},
            "pools": dict(sorted(Counter(f"{L.platform(r)}/{r['split']}/{(r.get('meta') or {}).get('v2_pool')}/"
                                         f"{r['provenance']}" for r in rs).items()))}
    out = ["# v2 data", "", "## Texts per platform, split and label", "",
           table(["platform", "train human", "train AI", "dev human", "dev AI", "test human", "test AI"], rows), ""]
    ind = [r for r in rs if L.platform(r) in L.IN_DOMAIN and r["provenance"] == "ai"]
    fc = Counter((L.family(r), r["split"]) for r in ind)
    fams = sorted({L.family(r) for r in ind}, key=lambda fam: -sum(fc[(fam, s)] for s in ("train", "dev", "test")))
    rows = [[fam, *[str(fc[(fam, s)]) for s in ("train", "dev", "test")]] for fam in fams]
    data["families"] = {fam: {s: fc[(fam, s)] for s in ("train", "dev", "test")} for fam in fams}
    out += ["## AI texts of the in-domain platforms by model family", "",
            "Claude and Seed write only for test groups (held out).", "",
            table(["family", "train", "dev", "test"], rows), ""]
    for name, title in (("generation_summary.json", "planned texts"), ("generation_summary_supplement.json",
                                                                       "training-only supplement")):
        path = V2 / name
        if path.exists():
            g = json.loads(path.read_text(encoding="utf-8"))
            rows = [[m, str(v["planned"]), str(v["accepted"]), f(v["rate"], True)] for m, v in g["by_model"].items()]
            data[name.removesuffix(".json")] = {k: v for k, v in g.items() if k != "log"}
            out += [f"## OpenRouter generation: {title}", "", table(["model", "planned", "accepted", "accepted %"], rows), ""]
    cache = REPO_ROOT / "data" / "raw" / "generation" / "v2_cache"
    if cache.exists():  # every request is cached once, with the cost OpenRouter reported
        cost, n = 0.0, 0
        for path in cache.rglob("*"):
            if path.is_file():
                try:
                    entry = json.loads(path.read_text(encoding="utf-8"))
                except ValueError:
                    continue
                cost += float(((entry.get("response") or {}).get("usage") or {}).get("cost") or 0)
                n += 1
        out += [f"OpenRouter requests: {n}, total cost ${cost:.2f} (descriptions, every attempt, all passes).", ""]
        data["openrouter"] = {"requests": n, "cost_usd": round(cost, 2)}
    mixes = {v: L.describe_mix(L.training_mix(v)) for v in ("balanced", "deepseek_only", "balanced_large")}
    data["mixes"] = mixes
    cells = sorted(mixes["balanced"]["cells"])
    out += ["## Training mix (texts per label in each cell; the same for every variant)", "",
            table(["cell", "texts per label"], [[cell, str(mixes["balanced"]["cells"][cell])] for cell in cells]), "",
            f"Total {mixes['balanced']['n']} texts. Balanced AI side by family: " +
            ", ".join(f"{k} {v}" for k, v in mixes["balanced"]["ai_by_family"].items()) +
            f" (DeepSeek {100 * mixes['balanced']['deepseek_share_ai']:.1f}%).", ""]
    return "\n".join(out), data


def main() -> int:
    if "--data" in sys.argv[1:]:
        text, data = data_report()
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "data.md").write_text(text, encoding="utf-8")
        (RESULTS / "data.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        print(text)
        return 0
    out = ["# v2 results", "", "AUROC: 0.5 is chance, 1 is perfect. Rates in %, at each detector's dev threshold "
           "(flags 5% of dev human texts, platforms weighted equally). FPR: human texts flagged; recall: AI texts flagged.", ""]
    choice = load("choice.json")
    dev = {n: load(f"dev_{n}.json") for n in VARIANTS + MAXENT + BASELINES}
    dev = {n: r for n, r in dev.items() if r}
    probes = {n: load(f"dev_{n}.json") for n in PROBES}
    probes = {n: r for n, r in probes.items() if r}
    if dev:
        out += ["## Dev (choice of the variant)", ""]
        if choice:
            out += [f"Chosen: **{NAMES[choice['chosen']]}** (eligible: {', '.join(choice['eligible']) or 'none'}).", ""]
        rows = [[NAMES[n], f(r["mean_family_auroc"]), *[f(r["auroc_by_platform"][p]) for p in PLATFORMS],
                 *[f(r["fpr_by_platform"][p], True) for p in PLATFORMS], f(r["fpr_cs"], True), f(r["fpr_mono"], True),
                 "yes" if r.get("meets_conditions") else "no"] for n, r in dev.items()]
        out += [table(["detector", "mean family AUROC", *[f"AUROC {p}" for p in PLATFORMS],
                       *[f"FPR {p}" for p in PLATFORMS], "FPR cs", "FPR mono", "meets"], rows), ""]
        rows = [[NAMES[n], f(r.get("mean_family_recall"), True), f(r.get("recall"), True), f(r.get("recall_1pct"), True),
                 f(r.get("balanced_accuracy"), True), f(r.get("f1_balanced"), True), f(r.get("worst_family_recall"), True),
                 f(r.get("worst_platform_auroc"))] for n, r in dev.items() if "mean_family_recall" in r]
        if rows:
            out += ["### Decisions at the threshold (dev)", "",
                    "Recall: AI texts caught when 5% of human texts are flagged (mean over families, and over all AI "
                    "texts); at 1%: the same at a threshold that flags 1% of human texts. Balanced accuracy and F1 as if "
                    "AI and human texts were equally many.", "",
                    table(["detector", "mean family recall", "recall", "recall at 1% FPR", "balanced accuracy", "F1",
                           "worst family recall", "worst platform AUROC"], rows), ""]
    nopunct = {n: r for n, r in dev.items() if r.get("nopunct")}
    if nopunct:
        rows = [[NAMES[n], f(r["auroc"]), f(r["nopunct"]["auroc"]), f(r["nopunct"]["fpr"], True), f(r["nopunct"]["recall"], True)]
                for n, r in nopunct.items()]
        out += ["### Without punctuation (dev)", "",
                "The same dev texts with punctuation, symbols and spacing removed, scored at the threshold of the texts as "
                "they are: how much a detector leans on format.", "",
                table(["detector", "AUROC", "AUROC without punctuation", "FPR", "recall"], rows), ""]
    if probes:
        rows = [[NAMES[n], f(r["auroc"]), *[f(r["auroc_by_platform"][p]) for p in PLATFORMS],
                 "ALARM" if r["auroc"] is not None and r["auroc"] > 0.6 else "ok"] for n, r in probes.items()]
        out += ["### Shortcut probes (dev): can one surface feature tell the training texts apart?", "",
                "A probe is the maxent classifier on a single surface feature; an AUROC above 0.6 would mean that the "
                "AI and human texts differ in that feature alone, which a detector could learn instead of the writing.", "",
                table(["probe", "AUROC", *[f"AUROC {p}" for p in PLATFORMS], ""], rows), ""]
    test = load("test.json")
    if test:
        dets = test["detectors"]
        out += ["## Test, in-domain (Weibo, Reddit, Xiaohongshu, Weibo replies)", "",
                "Held out: Claude Haiku 5.5 and Seed 2.0 Mini, families no variant saw in training.", ""]
        rows = [[NAMES[n], f(r["in_domain"]["auroc"]), *[f(r["in_domain"]["auroc_by_platform"][p]) for p in PLATFORMS],
                 f(r["in_domain"].get("auroc_seen")), f(r["in_domain"].get("auroc_held_out")),
                 f(r["in_domain"].get("recall_seen"), True), f(r["in_domain"].get("recall_held_out"), True)]
                for n, r in dets.items()]
        out += [table(["detector", "AUROC", *[f"AUROC {p}" for p in PLATFORMS], "AUROC seen families",
                       "AUROC held-out families", "recall seen", "recall held-out"], rows), ""]
        rows = [[NAMES[n], f(r["in_domain"].get("mean_family_recall"), True), f(r["in_domain"].get("recall"), True),
                 f(r["in_domain"].get("recall_1pct"), True), f(r["in_domain"].get("balanced_accuracy"), True),
                 f(r["in_domain"].get("f1_balanced"), True), f(r["in_domain"].get("worst_family_recall"), True)]
                for n, r in dets.items()]
        out += ["### Decisions at the dev threshold (in-domain test)", "",
                table(["detector", "mean family recall", "recall", "recall at 1% FPR", "balanced accuracy", "F1",
                       "worst family recall"], rows), ""]
        rows = [[NAMES[n], *[f(r["in_domain"]["fpr_by_platform"][p], True) for p in PLATFORMS],
                 f(r["in_domain"]["fpr_cs"], True), f(r["in_domain"]["fpr_mono"], True),
                 f(r["in_domain"]["recall_cs"], True), f(r["in_domain"]["recall_mono"], True)] for n, r in dets.items()]
        out += ["### False positives and code-switching", "",
                table(["detector", *[f"FPR {p}" for p in PLATFORMS], "FPR cs", "FPR mono", "recall cs", "recall mono"], rows), ""]
        rows = [[NAMES[n], f(r["in_domain"]["auroc"]), f(r["in_domain_nopunct"]["auroc"]),
                 f(r["in_domain_nopunct"]["fpr"], True), f(r["in_domain_nopunct"]["recall"], True)]
                for n, r in dets.items() if r.get("in_domain_nopunct")]
        if rows:
            out += ["### Without punctuation (in-domain test)", "",
                    "The same test texts with punctuation, symbols and spacing removed, at each detector's dev threshold.", "",
                    table(["detector", "AUROC", "AUROC without punctuation", "FPR", "recall"], rows), ""]
        fams = sorted({fam for r in dets.values() for fam in r["in_domain"]["recall_by_family"]})
        rows = [[NAMES[n], *[f(r["in_domain"]["recall_by_family"].get(fam), True) for fam in fams]] for n, r in dets.items()]
        out += ["### Recall by model family (in-domain test)", "", table(["detector", *fams], rows), ""]
        out += ["## Test, settings never trained on", "",
                "Douban: film reviews (unseen platform). Forum: students' sentences (unseen genre). C-ReD: external "
                "benchmark (news, Q&A, film reviews, academic writing, compositions; 9 LLMs).", ""]
        domains = sorted({d for r in dets.values() for d in r["cred"]["by_domain"]})
        rows = [[NAMES[n], f(r["douban"]["auroc"]), f(r["douban"]["fpr"], True), f(r["douban"]["recall"], True),
                 f(r["forum"]["auroc_cs"]), f(r["forum"]["auroc_mono"]), f(r["cred"]["auroc"]),
                 *[f(r["cred"]["by_domain"][d]["auroc"]) for d in domains]] for n, r in dets.items()]
        out += [table(["detector", "Douban AUROC", "Douban FPR", "Douban recall", "forum AUROC cs", "forum AUROC mono",
                       "C-ReD AUROC", *[f"C-ReD {d}" for d in domains]], rows), ""]
        rows = []
        for n, r in dets.items():
            pr = r["forum"].get("paired", {})
            rows.append([NAMES[n], *[x for who in ("human", "ai") for x in (
                f(pr.get(who, {}).get("share_cs_lower"), True),
                f"{pr[who]['p_value']:.1g}" if who in pr else "–",
                f"{f(pr.get(who, {}).get('flagged_cs'), True)} / {f(pr.get(who, {}).get('flagged_mono'), True)}")]])
        out += ["## Q2: the same content with and without English (forum sentences)", "",
                "Human: a student's code-switched sentence against its Chinese translation; AI: an AI sentence against "
                "its Chinese-only rewrite. Share of pairs where the code-switched version scores lower (50% = no "
                "effect), Wilcoxon p, and the share flagged (code-switched / Chinese-only).", "",
                table(["detector", "human: cs lower %", "p", "human flagged cs / mono", "AI: cs lower %", "p",
                       "AI flagged cs / mono"], rows), ""]
        conds = sorted({c for r in dets.values() for c in r["attack"]["flagged"]})
        rows = [[NAMES[n], *[f(r["attack"]["flagged"].get(c), True) for c in conds]] for n, r in dets.items()]
        out += ["## Attacks: share of AI comments flagged", "",
                "plain: ordinary AI comments; cs: told to code-switch; swap/syn: words swapped into English or synonyms "
                "after writing; humanize*: rewritten by an LLM to sound like a person.", "",
                table(["detector", *conds], rows), ""]
        chosen = test["chosen"]
        gens = sorted({g for d in dets[chosen]["cred"]["by_domain"].values() for g in d["auroc_by_generator"]})
        rows = [[d, *[f(dets[chosen]["cred"]["by_domain"][d]["auroc_by_generator"].get(g)) for g in gens]] for d in domains]
        out += [f"## C-ReD by generator ({NAMES[chosen]}, AUROC)", "", table(["domain", *gens], rows), ""]
    (RESULTS / "summary.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
