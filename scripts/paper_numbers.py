"""Write every number, table and figure of the paper from the result files.

    python scripts/paper_numbers.py            # reuses results/v2/paper_stats.json if its inputs are unchanged
    python scripts/paper_numbers.py --fresh    # recomputes the intervals

The paper reports the study's final version (docs/v2_plan.md). Everything comes from results/v2/:
test.json (the one test run), choice.json and dev_*.json (dev), data.json (counts; written by
scripts/v2_report.py --data), and the saved scores (scores/) with labels.jsonl (no text), from
which the intervals and paired comparisons are computed. Nothing is scored again. A few facts
about the shared data come from earlier tables (results/tables/: the source corpora, the trigram
LM, Q4's generation) and from the level rule's agreement with the judges (data/annotation/, not
in git); a number whose file is missing is written as a bold "??".

Writes paper/numbers.tex (one macro per number), paper/tables/{data,main,attacks,families}.tex,
paper/figures/flags.tex, and results/v2/paper_stats.json (the intervals and paired comparisons,
also for the slides). Intervals: 2,000 bootstrap resamples of groups (a human text and every AI
text written from it move together; for the attacks, a context post and every comment on it),
percentile 95%; paired comparisons use the same resamples for both detectors.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RES = REPO_ROOT / "results" / "v2"
OLD = REPO_ROOT / "results" / "tables"
PAPER = REPO_ROOT / "paper"
STATS = RES / "paper_stats.json"
B, SEED = 2000, 2026
IN_DOMAIN = ("weibo", "reddit", "xhs", "lccc")
BOTH = ("weibo", "reddit", "xhs")  # the platforms with code-switched and Chinese-only texts
HELD_OUT = ("Claude", "Seed")
RELEASED = ("aigc_short_zh", "hc3_roberta_zh", "fast_detectgpt", "binoculars")
MAXENT = ("maxent", "maxent_G1", "maxent_G1_G2", "maxent_G3")
FT = ("balanced", "balanced_ls", "deepseek_only", "balanced_aug", "balanced_large", "balanced_large_aug")
ENSEMBLE = "ens_ft"
DETECTORS = (*RELEASED, *MAXENT, *FT, ENSEMBLE)
MAIN = "balanced_large_aug"
STEM = {"aigc_short_zh": "Aigc", "hc3_roberta_zh": "Hc", "fast_detectgpt": "Fdg", "binoculars": "Bino",
        "maxent": "Maxent", "maxent_G1": "GOne", "maxent_G1_G2": "GOneTwo", "maxent_G3": "GThree",
        "balanced": "Bal", "balanced_ls": "Ls", "deepseek_only": "Ds", "balanced_aug": "Aug",
        "balanced_large": "Large", "balanced_large_aug": "Main", "ens_ft": "Ens"}
NAME = {"aigc_short_zh": "AIGC short", "hc3_roberta_zh": "HC3 RoBERTa", "fast_detectgpt": "Fast-DetectGPT",
        "binoculars": "Binoculars", "maxent": "G1+G2+G3", "maxent_G1": "G1 (n-grams)", "maxent_G1_G2": "G1+G2",
        "maxent_G3": "G3 (code-switching)", "balanced": "Balanced (rule's choice)", "balanced_ls": "+ label smoothing",
        "deepseek_only": "DeepSeek only", "balanced_aug": "+ punctuation dropout", "balanced_large": "Larger mix",
        "balanced_large_aug": r"\textbf{Larger + dropout (main)}", "ens_ft": "Ensemble of the six"}
PAIRS = [(MAIN, other) for other in ("balanced", "balanced_ls", "deepseek_only", "balanced_aug", "balanced_large",
                                     ENSEMBLE, "maxent", "aigc_short_zh")] + \
        [("deepseek_only", "balanced"), ("maxent", "maxent_G1")]
CONDITIONS = ("plain", "cs", "swap", "syn", "humanize", "humanize_gemma4")
COND_STEM = {"plain": "Plain", "cs": "Cs", "swap": "Swap", "syn": "Syn", "humanize": "Hum", "humanize_gemma4": "HumGemma"}
PLAT_STEM = {"weibo": "Weibo", "reddit": "Reddit", "xhs": "Xhs", "lccc": "Lccc"}
CRED_STEM = {"composition": "Comp", "film review": "Film", "news": "News", "paper": "Paper", "question answer": "Qa"}
LENGTH_BANDS = (("Short", 0, 25), ("Mid", 26, 50), ("Long", 51, 100), ("Longest", 101, 10 ** 9))
MISSING = r"\textbf{??}"


# --------------------------------------------------------------------------- formatting

def bad(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def num(x, d: int = 3) -> str:
    return MISSING if bad(x) else f"{x:.{d}f}"


def pct(x, d: int = 1) -> str:
    return MISSING if bad(x) else f"{100 * x:.{d}f}"


def count(n) -> str:
    return MISSING if bad(n) else f"{int(n):,}"


def signed(x, d: int = 1, scale: float = 100) -> str:
    """+1.2 or $-$1.2 (in points when scale is 100)."""
    if bad(x):
        return MISSING
    v = round(scale * x, d)
    if v == 0:
        return f"{0:.{d}f}"
    return ("$-$" if v < 0 else "+") + f"{abs(v):.{d}f}"


def interval(lo, hi, d: int = 1, scale: float = 100, sign: bool = False) -> str:
    if bad(lo) or bad(hi):
        return MISSING
    f = (lambda v: signed(v, d, scale)) if sign else (lambda v: f"{scale * v:.{d}f}")
    return f"[{f(lo)}, {f(hi)}]"


def pval(p) -> str:
    if bad(p):
        return MISSING
    if p <= 0:
        return r"$<10^{-300}$"
    if p < 1e-3:
        exponent = math.floor(math.log10(p))
        mantissa = round(p / 10 ** exponent)
        if mantissa == 10:
            mantissa, exponent = 1, exponent + 1
        return rf"${mantissa}\times10^{{{exponent}}}$"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


# --------------------------------------------------------------------------- inputs

def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


_SCORES: dict = {}


def score_map(split: str, name: str) -> dict:
    if (split, name) not in _SCORES:
        path = RES / "scores" / f"{split}_{name}.jsonl"
        _SCORES[(split, name)] = {r["id"]: (np.nan if r["score"] is None else float(r["score"]))
                                  for r in read_jsonl(path)} if path.exists() else {}
    return _SCORES[(split, name)]


def scores(name: str, split: str, ids: list[str], dev_ids: list[str]) -> np.ndarray:
    """Saved scores in the order of ``ids`` (NaN where there is none); the ensemble is the mean of
    its members' margins, each standardized on the dev texts, as in scripts/v2_lab.py."""
    if name == ENSEMBLE:
        z = []
        for member in FT:
            dev = score_map("dev", member)
            d = np.array([dev.get(i, np.nan) for i in dev_ids], dtype=float)
            mu, sd = float(np.nanmean(d)), float(np.nanstd(d)) or 1.0
            s = score_map(split, member)
            z.append((np.array([s.get(i, np.nan) for i in ids], dtype=float) - mu) / sd)
        return np.mean(z, axis=0)
    s = score_map(split, name)
    return np.array([s.get(i, np.nan) for i in ids], dtype=float)


# --------------------------------------------------------------------------- weighted measures

def wrate(flag: np.ndarray, w: np.ndarray, mask: np.ndarray) -> float:
    den = w[mask].sum()
    return float((w[mask] * flag[mask]).sum() / den) if den > 0 else np.nan


def wauc(u: np.ndarray, n_u: int, w: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> float:
    """AUROC of the texts in ``pos`` against those in ``neg`` with weights ``w`` (a bootstrap
    resample's counts); ``u`` is each text's index among the sorted distinct scores (ties count 1/2)."""
    a = np.bincount(u[pos], w[pos], n_u)
    h = np.bincount(u[neg], w[neg], n_u)
    den = a.sum() * h.sum()
    if den == 0:
        return np.nan
    below = np.cumsum(h) - h
    return float((a * (below + 0.5 * h)).sum() / den)


class Panel:
    """The in-domain test texts as arrays, and every detector's scores and flags on them."""

    def __init__(self, rows: list[dict], test: dict, dev_ids: list[str]):
        self.ids = [r["id"] for r in rows]
        self.ai = np.array([r["provenance"] == "ai" for r in rows])
        self.plat = np.array([r["platform"] for r in rows])
        self.cond = np.array([r["condition"] for r in rows])
        self.fam = np.array([r["family"] or "" for r in rows])
        self.chars = np.array([r["chars"] for r in rows])
        self.pool = np.array([r.get("pool") or "" for r in rows])
        self.groups, self.gi = np.unique([r["group"] for r in rows], return_inverse=True)
        self.fams = sorted(set(self.fam[self.ai]))
        self.held = self.ai & np.isin(self.fam, HELD_OUT)
        self.det = {}
        for n in DETECTORS:
            if n not in test:
                continue
            s = scores(n, "test", self.ids, dev_ids)
            ok = np.isfinite(s)
            _, u = np.unique(np.where(ok, s, np.inf), return_inverse=True)
            d = test[n]["in_domain"]
            self.det[n] = {"s": s, "ok": ok, "u": u, "n_u": int(u.max()) + 1, "flag": s >= d["threshold"],
                           "flag1": s >= d["threshold_1pct"] if d.get("threshold_1pct") is not None else None}

    def measures(self, n: str, w: np.ndarray) -> dict:
        d = self.det[n]
        ok, flag, u, n_u = d["ok"], d["flag"], d["u"], d["n_u"]
        ai, hu = self.ai & ok, ~self.ai & ok
        out = {"auroc": wauc(u, n_u, w, ai, hu), "auroc_held": wauc(u, n_u, w, self.held & ok, hu),
               "recall": wrate(flag, w, ai), "fpr": wrate(flag, w, hu), "recall_held": wrate(flag, w, self.held & ok),
               "recall_seen": wrate(flag, w, ai & ~self.held)}
        fam = [wrate(flag, w, ai & (self.fam == f)) for f in self.fams]
        out["mfr"] = float(np.nanmean(fam))
        out["bacc"] = (out["recall"] + 1 - out["fpr"]) / 2
        if d["flag1"] is not None:
            out["recall_1pct"] = wrate(d["flag1"], w, ai)
        gaps = defaultdict(list)
        for p in BOTH:
            at = self.plat == p
            cs, mono = at & (self.cond == "cs"), at & (self.cond == "mono")
            gaps["gap_fpr"].append(wrate(flag, w, hu & cs) - wrate(flag, w, hu & mono))
            gaps["gap_recall"].append(wrate(flag, w, ai & cs) - wrate(flag, w, ai & mono))
            a_cs, a_mono = wauc(u, n_u, w, ai & cs, hu & cs), wauc(u, n_u, w, ai & mono, hu & mono)
            gaps["auroc_cs"].append(a_cs)
            gaps["auroc_mono"].append(a_mono)
            gaps["gap_auroc"].append(a_cs - a_mono)
        out.update({k: float(np.mean(v)) for k, v in gaps.items()})
        return out


def bootstrap(panel: Panel) -> dict:
    """Point estimates and percentile intervals of every measure, and of the paired differences."""
    ones = np.ones(len(panel.ids))
    point = {n: panel.measures(n, ones) for n in panel.det}
    rng = np.random.default_rng(SEED)
    k = len(panel.groups)
    draws = defaultdict(lambda: defaultdict(list))
    for _ in range(B):
        w = np.bincount(rng.integers(0, k, k), minlength=k)[panel.gi].astype(float)
        for n in panel.det:
            for key, v in panel.measures(n, w).items():
                draws[n][key].append(v)
    out = {"detectors": {}, "pairs": {}}
    for n in panel.det:
        out["detectors"][n] = {key: {"point": point[n][key], "lo": float(np.nanpercentile(v, 2.5)),
                                     "hi": float(np.nanpercentile(v, 97.5))} for key, v in draws[n].items()}
    for a, b in PAIRS:
        if a in panel.det and b in panel.det:
            res = {}
            for key in point[a]:
                if key in point[b]:
                    diff = np.array(draws[a][key]) - np.array(draws[b][key])
                    res[key] = {"point": point[a][key] - point[b][key], "lo": float(np.nanpercentile(diff, 2.5)),
                                "hi": float(np.nanpercentile(diff, 97.5))}
            out["pairs"][f"{a}|{b}"] = res
    return out


def attacks(rows: list[dict], test: dict, dev_ids: list[str]) -> dict:
    """Each attack condition against the plain comment on the same post by the same generator: the
    paired change in the share flagged at the detector's dev threshold, with an interval from
    resampling the context posts."""
    ids = [r["id"] for r in rows]
    key = [f"{r['group']}|{r['family']}" for r in rows]
    cond = [r["attack_condition"] for r in rows]
    contexts = sorted({r["group"] for r in rows})
    index = {g: i for i, g in enumerate(contexts)}
    rng = np.random.default_rng(SEED)
    picks = [np.bincount(rng.integers(0, len(contexts), len(contexts)), minlength=len(contexts)) for _ in range(B)]
    out = {}
    for n in DETECTORS:
        if n not in test:
            continue
        flag = scores(n, "test", ids, dev_ids) >= test[n]["threshold"]
        plain = {k: f for k, f, c in zip(key, flag, cond) if c == "plain"}
        res = {}
        for c in CONDITIONS[1:]:
            idx = [i for i in range(len(rows)) if cond[i] == c and key[i] in plain]
            d = np.array([float(flag[i]) - float(plain[key[i]]) for i in idx])
            g = np.array([index[rows[i]["group"]] for i in idx])
            sums, counts = np.bincount(g, d, len(contexts)), np.bincount(g, None, len(contexts))
            boot = [float((p * sums).sum() / (p * counts).sum()) for p in picks]
            res[c] = {"n": len(idx), "diff": float(d.mean()), "lo": float(np.percentile(boot, 2.5)),
                      "hi": float(np.percentile(boot, 97.5)),
                      "plain": float(np.mean([plain[key[i]] for i in idx])), "attacked": float(np.mean(flag[idx]))}
        out[n] = res
    return out


def error_analysis(panel: Panel) -> dict:
    """The main model's misses and false positives on the in-domain test texts (point estimates)."""
    d = panel.det[MAIN]
    flag, ai, hu = d["flag"], panel.ai & d["ok"], ~panel.ai & d["ok"]
    ones = np.ones(len(panel.ids))
    out = {}
    for name, lo, hi in LENGTH_BANDS:
        band = (panel.chars >= lo) & (panel.chars <= hi)
        out[f"recall_{name}"] = wrate(flag, ones, ai & band)
        out[f"fpr_{name}"] = wrate(flag, ones, hu & band)
        out[f"n_ai_{name}"] = int((ai & band).sum())
    every = np.all([panel.det[v]["flag"] for v in FT if v in panel.det], axis=0)
    none = ~np.any([panel.det[v]["flag"] for v in FT if v in panel.det], axis=0)
    miss, fp = ai & ~flag, hu & flag
    out.update(n_miss=int(miss.sum()), miss_by_all=float((miss & none).sum() / max(1, miss.sum())),
               n_fp=int(fp.sum()), fp_by_all=float((fp & every).sum() / max(1, fp.sum())))
    for pool in ("rednote", "openrouter"):
        out[f"recall_xhs_{pool}"] = wrate(flag, ones, ai & (panel.plat == "xhs") & (panel.pool == pool))
    return out


def by_platform_condition(panel: Panel) -> dict:
    """Point estimates per platform with both kinds of text: false-positive rate, recall and AUROC
    on code-switched and on Chinese-only texts."""
    ones = np.ones(len(panel.ids))
    out = {}
    for n, d in panel.det.items():
        ai, hu = panel.ai & d["ok"], ~panel.ai & d["ok"]
        out[n] = {}
        for p in BOTH:
            e = {}
            for c in ("cs", "mono"):
                at = (panel.plat == p) & (panel.cond == c)
                e[f"fpr_{c}"], e[f"recall_{c}"] = wrate(d["flag"], ones, hu & at), wrate(d["flag"], ones, ai & at)
                e[f"auroc_{c}"] = wauc(d["u"], d["n_u"], ones, ai & at, hu & at)
            out[n][p] = e
    return out


def fingerprint() -> dict:
    files = [RES / "test.json", RES / "labels.jsonl", *sorted((RES / "scores").glob("*.jsonl"))]
    return {str(p.relative_to(REPO_ROOT)): [p.stat().st_size, int(p.stat().st_mtime)] for p in files if p.exists()}


def compute_stats(labels: list[dict], test: dict, fresh: bool) -> dict:
    old = load(STATS)
    if old and not fresh and old.get("inputs") == fingerprint() and old.get("B") == B and "by_platform" in old:
        return old
    dev_ids = [r["id"] for r in labels if r["split"] == "dev"]
    rows = [r for r in labels if r["split"] == "test" and r["platform"] in IN_DOMAIN]
    panel = Panel(rows, test, dev_ids)
    for n, d in panel.det.items():  # the saved scores and labels reproduce the test run's numbers
        t = test[n]["in_domain"]
        ones = np.ones(len(rows))
        m = panel.measures(n, ones)
        if abs(m["auroc"] - t["auroc"]) > 6e-4 or abs(m["recall"] - t["recall"]) > 6e-4 or abs(m["fpr"] - t["fpr"]) > 6e-4:
            raise SystemExit(f"{n}: the saved scores do not reproduce results/v2/test.json "
                             f"({m['auroc']:.4f}/{t['auroc']}, {m['recall']:.4f}/{t['recall']}, {m['fpr']:.4f}/{t['fpr']})")
    print(f"bootstrap: {len(rows)} texts, {len(panel.groups)} groups, {B} resamples, {len(panel.det)} detectors", flush=True)
    stats = {"B": B, "seed": SEED, "inputs": fingerprint(), "in_domain": bootstrap(panel),
             "attacks": attacks([r for r in labels if r["split"] == "test" and r["platform"] == "attack"], test, dev_ids),
             "errors": error_analysis(panel), "by_platform": by_platform_condition(panel)}
    STATS.write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return stats


def platform_macros(stats: dict) -> dict:
    m = {}
    for n, plats in stats["by_platform"].items():
        for p, e in plats.items():
            for c, cs in (("cs", "Cs"), ("mono", "Mono")):
                m[f"{STEM[n]}Fpr{cs}{PLAT_STEM[p]}"] = pct(e[f"fpr_{c}"])
                m[f"{STEM[n]}Recall{cs}{PLAT_STEM[p]}"] = pct(e[f"recall_{c}"])
                m[f"{STEM[n]}Auc{cs}{PLAT_STEM[p]}"] = num(e[f"auroc_{c}"])
    return m


def forum_bound(test: dict) -> dict:
    """An upper bound on the released detectors' Q2 p-values, for one sentence of the paper."""
    ps = [((test[n]["forum"].get("paired") or {}).get(who) or {}).get("p_value") for n in RELEASED if n in test
          for who in ("human", "ai")]
    ps = [p for p in ps if p is not None]
    if not ps:
        return {"ReleasedForumPBound": MISSING}
    return {"ReleasedForumPBound": rf"$10^{{{math.ceil(math.log10(max(ps)))}}}$"}


# --------------------------------------------------------------------------- macros

def detector_macros(n: str, t: dict, dev: dict, st: dict, att: dict) -> dict:
    k = STEM[n]
    m = {}
    i = t.get("in_domain") or {}
    m[f"{k}Auc"], m[f"{k}AucHeld"], m[f"{k}AucSeen"] = num(i.get("auroc")), num(i.get("auroc_held_out")), num(i.get("auroc_seen"))
    for key, mk in (("recall", "Recall"), ("fpr", "Fpr"), ("recall_1pct", "RecallOne"), ("fpr_1pct", "FprOne"),
                    ("mean_family_recall", "Mfr"), ("worst_family_recall", "WorstFam"), ("balanced_accuracy", "Bacc"),
                    ("f1_balanced", "FOne"), ("accuracy", "Acc"), ("recall_held_out", "RecallHeld"),
                    ("recall_seen", "RecallSeen"), ("recall_cs", "RecallCs"), ("recall_mono", "RecallMono"),
                    ("fpr_cs", "FprCs"), ("fpr_mono", "FprMono")):
        m[f"{k}{mk}"] = pct(i.get(key))
    m[f"{k}FprGapPooled"] = signed(i["fpr_cs"] - i["fpr_mono"]) if i.get("fpr_cs") is not None else MISSING
    m[f"{k}WorstPlatAuc"] = num(i.get("worst_platform_auroc"))
    for p, ps in PLAT_STEM.items():
        m[f"{k}Auc{ps}"] = num((i.get("auroc_by_platform") or {}).get(p))
        m[f"{k}Recall{ps}"] = pct((i.get("recall_by_platform") or {}).get(p))
        m[f"{k}Fpr{ps}"] = pct((i.get("fpr_by_platform") or {}).get(p))
    for f, v in (i.get("recall_by_family") or {}).items():
        m[f"{k}Rec{f}"] = pct(v)
    for f, v in (i.get("auroc_by_family") or {}).items():
        m[f"{k}Auc{f}"] = num(v)
    # intervals and gaps (code-switched minus Chinese-only, mean over the platforms with both)
    for key, mk, kind in (("auroc", "Auc", "auc"), ("auroc_held", "AucHeld", "auc"), ("recall", "Recall", "rate"),
                          ("fpr", "Fpr", "rate"), ("mfr", "Mfr", "rate"), ("bacc", "Bacc", "rate"),
                          ("recall_held", "RecallHeld", "rate"), ("recall_1pct", "RecallOne", "rate")):
        e = st.get(key)
        if e:
            m[f"{k}{mk}Ci"] = interval(e["lo"], e["hi"], 3, 1) if kind == "auc" else interval(e["lo"], e["hi"])
    for key, mk in (("gap_fpr", "GapFpr"), ("gap_recall", "GapRecall")):
        e = st.get(key)
        if e:
            m[f"{k}{mk}"], m[f"{k}{mk}Ci"] = signed(e["point"]), interval(e["lo"], e["hi"], sign=True)
            m[f"{k}{mk}Abs"] = f"{abs(100 * e['point']):.1f}"
    for key, mk in (("auroc_cs", "AucCsMean"), ("auroc_mono", "AucMonoMean")):
        if st.get(key):
            m[f"{k}{mk}"] = num(st[key]["point"])
    if st.get("gap_auroc"):
        e = st["gap_auroc"]
        m[f"{k}GapAuc"], m[f"{k}GapAucCi"] = signed(e["point"], 3, 1), interval(e["lo"], e["hi"], 3, 1, sign=True)
    # without punctuation
    npu = t.get("in_domain_nopunct") or {}
    m[f"{k}NpAuc"], m[f"{k}NpFpr"], m[f"{k}NpRecall"] = num(npu.get("auroc")), pct(npu.get("fpr")), pct(npu.get("recall"))
    # Douban, forum, C-ReD
    db = t.get("douban") or {}
    for key, mk in (("auroc", "DoubanAuc"), ("auroc_cs", "DoubanAucCs"), ("auroc_mono", "DoubanAucMono")):
        m[f"{k}{mk}"] = num(db.get(key))
    for key, mk in (("fpr", "DoubanFpr"), ("fpr_cs", "DoubanFprCs"), ("fpr_mono", "DoubanFprMono"), ("recall", "DoubanRecall")):
        m[f"{k}{mk}"] = pct(db.get(key))
    fo = t.get("forum") or {}
    m[f"{k}ForumAucCs"], m[f"{k}ForumAucMono"] = num(fo.get("auroc_cs")), num(fo.get("auroc_mono"))
    for key, mk in (("ai/topic", "AiTopic"), ("ai/mono_rewrite", "AiRewrite"), ("human/original", "HumanOriginal"),
                    ("human/translation", "HumanTranslation"), ("human/control", "HumanControl")):
        m[f"{k}ForumFlag{mk}"] = pct((fo.get("flagged") or {}).get(key))
    for who, ws in (("human", "Human"), ("ai", "Ai")):
        pr = (fo.get("paired") or {}).get(who) or {}
        m[f"{k}Forum{ws}N"] = count(pr.get("n"))
        m[f"{k}Forum{ws}Lower"] = pct(pr.get("share_cs_lower"))
        m[f"{k}Forum{ws}Higher"] = pct(1 - pr["share_cs_lower"]) if pr.get("share_cs_lower") is not None else MISSING
        m[f"{k}Forum{ws}P"] = pval(pr.get("p_value"))
        m[f"{k}Forum{ws}FlagCs"], m[f"{k}Forum{ws}FlagMono"] = pct(pr.get("flagged_cs")), pct(pr.get("flagged_mono"))
        m[f"{k}Forum{ws}FlagP"] = pval(pr.get("flagged_p_value"))
    cr = t.get("cred") or {}
    m[f"{k}CredAuc"] = num(cr.get("auroc"))
    doubao = []
    for dom, ds in CRED_STEM.items():
        e = (cr.get("by_domain") or {}).get(dom) or {}
        m[f"{k}Cred{ds}Auc"], m[f"{k}Cred{ds}Fpr"], m[f"{k}Cred{ds}Recall"] = num(e.get("auroc")), pct(e.get("fpr")), pct(e.get("recall"))
        if (e.get("auroc_by_generator") or {}).get("doubao-1.5-pro") is not None:
            doubao.append(e["auroc_by_generator"]["doubao-1.5-pro"])
    m[f"{k}CredDoubaoMin"], m[f"{k}CredDoubaoMax"] = (num(min(doubao)), num(max(doubao))) if doubao else (MISSING, MISSING)
    # attacks: the share flagged of every comment of a condition, and the paired change against plain
    a = t.get("attack") or {}
    for c, cs in COND_STEM.items():
        m[f"{k}Q{cs}"] = pct((a.get("flagged") or {}).get(c))
        for f in ("DeepSeek", "Qwen", "InternLM", "Gemma"):
            m[f"{k}Q{cs}{f}"] = pct((a.get("flagged_by_family") or {}).get(f"{c}/{f}"))
    for c, e in (att or {}).items():
        cs = COND_STEM[c]
        m[f"{k}D{cs}"], m[f"{k}D{cs}Abs"] = signed(e["diff"]), f"{abs(100 * e['diff']):.1f}"
        m[f"{k}D{cs}Ci"] = interval(e["lo"], e["hi"], sign=True)
        m[f"{k}D{cs}N"] = count(e["n"])
        m[f"{k}Q{cs}PairPlain"], m[f"{k}Q{cs}Pair"] = pct(e["plain"]), pct(e["attacked"])
    if att:
        worst = min(e["diff"] for e in att.values())
        m[f"{k}DWorstAbs"] = f"{abs(100 * worst):.1f}"
    # dev
    if dev:
        m[f"{k}DevAuc"], m[f"{k}DevMeanFamAuc"] = num(dev.get("auroc")), num(dev.get("mean_family_auroc"))
        for key, mk in (("mean_family_recall", "DevMfr"), ("recall", "DevRecall"), ("fpr", "DevFpr"),
                        ("balanced_accuracy", "DevBacc"), ("recall_1pct", "DevRecallOne"), ("fpr_cs", "DevFprCs"),
                        ("fpr_mono", "DevFprMono")):
            m[f"{k}{mk}"] = pct(dev.get(key))
        npd = dev.get("nopunct") or {}
        m[f"{k}DevNpAuc"], m[f"{k}DevNpRecall"], m[f"{k}DevNpFpr"] = num(npd.get("auroc")), pct(npd.get("recall")), pct(npd.get("fpr"))
        if dev.get("fpr_cs") is not None:
            m[f"{k}DevFprGap"] = signed(dev["fpr_cs"] - dev["fpr_mono"])
    return m


def pair_macros(stats: dict) -> dict:
    m = {}
    for key, res in stats["in_domain"]["pairs"].items():
        a, b = key.split("|")
        stem = f"Diff{STEM[a]}{STEM[b]}"
        for measure, mk, auc in (("auroc", "Auc", True), ("auroc_held", "AucHeld", True), ("recall", "Recall", False),
                                 ("fpr", "Fpr", False), ("mfr", "Mfr", False), ("bacc", "Bacc", False),
                                 ("recall_held", "RecallHeld", False), ("recall_1pct", "RecallOne", False),
                                 ("gap_fpr", "GapFpr", False)):
            e = res.get(measure)
            if not e:
                continue
            scale, d = (1, 3) if auc else (100, 1)
            m[f"{stem}{mk}"] = signed(e["point"], d, scale)
            m[f"{stem}{mk}Abs"] = f"{abs(scale * e['point']):.{d}f}"
            m[f"{stem}{mk}Ci"] = interval(e["lo"], e["hi"], d, scale, sign=True)
    return m


def data_macros(data: dict, labels: list[dict], test: dict) -> dict:
    m = {}
    texts = data.get("texts") or {}
    total = 0
    for p, e in texts.items():
        for key, v in e.items():
            s, prov = key.split("/")
            m[f"N{p.capitalize()}{s.capitalize()}{prov.capitalize()}"] = count(v)
            if s == "test":
                total += v
    m["NTestTexts"] = count(total or None)
    ind = [r for r in labels if r["split"] == "test" and r["platform"] in IN_DOMAIN]
    m["NTestInDomain"] = count(len(ind) or None)
    m["NTestInDomainHuman"] = count(sum(r["provenance"] == "human" for r in ind) or None)
    m["NTestInDomainAi"] = count(sum(r["provenance"] == "ai" for r in ind) or None)
    m["NTestGroups"] = count(len({r["group"] for r in ind}) or None)
    m["NTestHeld"] = count(sum(r["family"] in HELD_OUT for r in ind) or None)
    m["NTestFamilies"] = count(len({r["family"] for r in ind if r["provenance"] == "ai"}) or None)
    m["TestMedianChars"] = count(int(np.median([r["chars"] for r in ind]))) if ind else MISSING
    for p in ("douban", "forum", "attack", "cred"):
        rs = [r for r in labels if r["split"] == "test" and r["platform"] == p]
        m[f"{p.capitalize()}MedianChars"] = count(int(np.median([r["chars"] for r in rs]))) if rs else MISSING
    for p in ("lccc", "weibo", "reddit", "xhs"):
        rs = [r for r in ind if r["platform"] == p]
        m[f"{p.capitalize()}MedianChars"] = count(int(np.median([r["chars"] for r in rs]))) if rs else MISSING
    att = [r for r in labels if r["split"] == "test" and r["platform"] == "attack"]
    m["QContexts"] = count(len({r["group"] for r in att}) or None)
    for c, cs in COND_STEM.items():
        m[f"QN{cs}"] = count(sum(r["attack_condition"] == c for r in att) or None)
    fam = data.get("families") or {}
    for f, e in fam.items():
        for s in ("train", "dev", "test"):
            m[f"Fam{s.capitalize()}{f}"] = count(e.get(s))
    m["NFamilies"] = count(len(fam) or None)
    pools = data.get("pools") or {}
    m["NHumanCsRest"] = count(pools.get("weibo/train/human_cs/human"))
    ai_in = {k: v for k, v in pools.items() if k.split("/")[0] in IN_DOMAIN and k.endswith("/ai")}
    if ai_in:
        share = sum(v for k, v in ai_in.items() if k.split("/")[2] == "openrouter") / sum(ai_in.values())
        m["OpenRouterShare"] = pct(share, 0)
        m["NAiInDomain"] = count(sum(ai_in.values()))
    mixes = data.get("mixes") or {}
    for v, vs in (("balanced", "Balanced"), ("balanced_large", "Large"), ("deepseek_only", "Ds")):
        e = mixes.get(v) or {}
        m[f"NMix{vs}"] = count(e.get("n"))
        m[f"DsShare{vs}"] = pct(e.get("deepseek_share_ai"))
        m[f"NMix{vs}Families"] = count(len(e.get("ai_by_family") or {}) or None)
    gen = data.get("generation_summary") or {}
    sup = data.get("generation_summary_supplement") or {}
    m["NPlanned"], m["NAccepted"] = count(gen.get("planned")), count(gen.get("accepted"))
    m["NPlannedSup"], m["NAcceptedSup"] = count(sup.get("planned")), count(sup.get("accepted"))
    rates = {k: v["rate"] for k, v in (gen.get("by_model") or {}).items()}
    if rates:
        lo, hi = min(rates, key=rates.get), max(rates, key=rates.get)
        m["AccMin"], m["AccMax"] = pct(rates[lo]), pct(rates[hi])
        m["AccMinModel"], m["AccMaxModel"] = MODEL_NAME.get(lo, lo), MODEL_NAME.get(hi, hi)
    o = data.get("openrouter") or {}
    m["NRequests"], m["Cost"] = count(o.get("requests")), num(o.get("cost_usd"), 2)
    m["NDetectors"] = count(len(test) or None)
    return m


MODEL_NAME = {"claude-haiku-5.5": "Claude Haiku 5.5", "deepseek-v4.1-flash": "DeepSeek-V4.1-Flash",
              "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite", "glm-5.3-flash": "GLM-5.3-Flash", "gpt-6-luna": "GPT-6 Luna",
              "hy4-flash": "Hunyuan HY4-Flash", "kimi-k2.5": "Kimi-K2.5", "llama-4-scout": "Llama 4 Scout",
              "minimax-m3.1-flash": "MiniMax-M3.1-Flash", "mistral-small-2603": "Mistral Small 2603",
              "qwen3.8-flash": "Qwen3.8-Flash", "seed-2.0-mini": "Seed 2.0 Mini"}


def shared_data_macros() -> dict:
    """Facts about the shared data from earlier tables: the source corpora, the trigram LM, the
    level rule's agreement with the judges, and Q4's generation."""
    sources = load(OLD / "source_stats.json") or {}
    lm = load(OLD / "lm_perplexity.json") or {}
    agree = load(REPO_ROOT / "data" / "annotation" / "screening" / "round4" / "agreement.json") or {}
    runs = (load(OLD / "attack_generation.json") or {}).get("runs", {})
    m = {"NWeiboPosts": count((sources.get("weibo_senti_100k") or {}).get("posts")),
         "NRedditPosts": count((sources.get("reddit_china_irl") or {}).get("posts")),
         "NPoolTexts": count(lm.get("pool_texts")),
         "PplKN": num((lm.get("best_kn") or {}).get("dev_perplexity"), 1),
         "PplAddK": count(round(lm["best_add_k"]["dev_perplexity"])) if lm.get("best_add_k") else MISSING,
         "KappaFinal": num(agree.get("kappa_yes_no"), 2), "ScreenFinalN": count(agree.get("n")),
         "PrecisionFinal": pct(agree.get("block_a_precision"), 0), "ScreenPrecisionN": count(agree.get("block_a_n"))}
    for g, gs in (("deepseek-flash", "Deep"), ("qwen3.5-4b", "Qwen"), ("internlm3-8b", "Intern"), ("gemma-4-e4b", "Gemma")):
        run = (runs.get(g) or {}).get(f"cs/{g}") or {}
        m[f"QFirst{gs}"] = pct(run.get("first_try_accept_rate"), 0)
    return m


def mechanism_macros() -> dict:
    """scripts/v2_mechanism.py (dev only): how surprising English tokens are to the zero-shot
    detectors' scoring model."""
    mech = load(RES / "dev_mechanism.json") or {}
    m = {}
    for who, ws in (("human", "Human"), ("ai", "Ai")):
        e = mech.get(who) or {}
        m[f"MechLatinShare{ws}"] = pct(e.get("latin_share"))
        m[f"MechSurpLatin{ws}"] = num(e.get("mean_surprisal_latin"), 1)
        m[f"MechSurpOther{ws}"] = num(e.get("mean_surprisal_other"), 1)
        m[f"MechTextAll{ws}"] = num(e.get("text_mean_surprisal_all"), 2)
        m[f"MechTextZh{ws}"] = num(e.get("text_mean_surprisal_without_latin"), 2)
        m[f"MechTexts{ws}"] = count(e.get("texts"))
    return m


def probe_macros() -> dict:
    m = {}
    for p, ps in (("probe_length", "Length"), ("probe_format", "Format"), ("probe_english_share", "English")):
        m[f"Probe{ps}"] = num((load(RES / f"dev_{p}.json") or {}).get("auroc"), 2)
    return m


def choice_macros(choice: dict) -> dict:
    if not choice:
        return {}
    return {"ChoiceDate": choice.get("date", MISSING), "OverrideDate": (choice.get("override") or {}).get("date", MISSING),
            "NEligible": count(len(choice.get("eligible") or []) or None),
            "NVariants": count(len(choice.get("mean_family_recall") or {}) or None)}


def error_macros(err: dict) -> dict:
    m = {}
    for name, lo, hi in LENGTH_BANDS:
        m[f"MainRecall{name}"], m[f"MainFpr{name}"] = pct(err.get(f"recall_{name}")), pct(err.get(f"fpr_{name}"))
        m[f"MainNAi{name}"] = count(err.get(f"n_ai_{name}"))
    m["MainNMiss"], m["MainMissByAll"] = count(err.get("n_miss")), pct(err.get("miss_by_all"), 0)
    m["MainNFp"], m["MainFpByAll"] = count(err.get("n_fp")), pct(err.get("fp_by_all"), 0)
    m["MainRecallXhsRednote"], m["MainRecallXhsOpenrouter"] = pct(err.get("recall_xhs_rednote")), pct(err.get("recall_xhs_openrouter"))
    return m


# --------------------------------------------------------------------------- tables and figure

def write_data_table(data: dict) -> None:
    texts = data.get("texts") or {}
    rows = (("weibo", "Weibo posts"), ("reddit", "Reddit comments"), ("xhs", "Xiaohongshu notes"), ("lccc", "Weibo replies"),
            None, ("douban", "Douban reviews"), ("forum", "Forum sentences"), ("attack", "Q4 comments"), ("cred", "C-ReD"))
    lines = [r"% Written by scripts/paper_numbers.py from results/v2/data.json. Do not edit by hand.",
             r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Train} & \multicolumn{2}{c}{Dev} & \multicolumn{2}{c}{Test} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r" & human & AI & human & AI & human & AI \\", r"\midrule"]
    for row in rows:
        if row is None:
            lines.append(r"\midrule")
            continue
        p, label = row
        e = texts.get(p) or {}
        cells = [f"{e.get(f'{s}/{prov}', 0):,}" if e.get(f"{s}/{prov}") else "--"
                 for s in ("train", "dev", "test") for prov in ("human", "ai")]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "tables" / "data.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_main_table(test: dict) -> None:
    head = [r"% Written by scripts/paper_numbers.py from results/v2/test.json. Do not edit by hand.",
            r"\begin{tabular}{@{}lccccccccccc@{}}", r"\toprule",
            r" & \multicolumn{6}{c}{Four platforms (in-domain test)} & No punct. & \multicolumn{2}{c}{Douban} & Forum & C-ReD \\",
            r"\cmidrule(lr){2-7}\cmidrule(lr){8-8}\cmidrule(lr){9-10}\cmidrule(lr){11-11}\cmidrule(lr){12-12}",
            r"Detector & AUROC & \makecell{AUROC\\unseen} & Recall & FPR & \makecell{Recall\\at 1\%} & \makecell{Mean fam.\\recall}"
            r" & Recall & AUROC & FPR & AUROC & AUROC \\", r"\midrule"]
    lines = list(head)
    for title, names in (("Released", RELEASED), ("Ours: maxent", MAXENT), ("Ours: fine-tuned encoder", (*FT, ENSEMBLE))):
        lines.append(rf"\multicolumn{{12}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for n in names:
            t = test.get(n)
            if not t:
                continue
            i, npu, db = t["in_domain"], t.get("in_domain_nopunct") or {}, t["douban"]
            cells = [num(i["auroc"]), num(i.get("auroc_held_out")), pct(i["recall"]), pct(i["fpr"]),
                     pct(i.get("recall_1pct")), pct(i["mean_family_recall"]), pct(npu.get("recall")) if npu else "--",
                     num(db["auroc"]), pct(db["fpr"]), num(t["forum"]["auroc_cs"]), num(t["cred"]["auroc"])]
            lines.append(rf"\quad {NAME[n]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "tables" / "main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


ATTACK_ROWS = ("aigc_short_zh", "hc3_roberta_zh", "fast_detectgpt", "binoculars", None, "maxent_G1", "maxent", None,
               "balanced", "balanced_large_aug", ENSEMBLE)


def write_attack_table(test: dict, att: dict) -> None:
    lines = [r"% Written by scripts/paper_numbers.py from results/v2/test.json and the saved scores. Do not edit by hand.",
             r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{Prompt and edits} & & \multicolumn{2}{c}{Rewritten to sound human} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){6-7}",
             r"Detector & Plain & cs & swap & syn & by DeepSeek & by Gemma \\", r"\midrule"]
    for n in ATTACK_ROWS:
        if n is None:
            lines.append(r"\midrule")
            continue
        if n not in att:
            continue
        cells = [pct(test[n]["attack"]["flagged"]["plain"])]
        for c in ("cs", "swap", "syn", "humanize", "humanize_gemma4"):
            e = att[n][c]
            cells.append(signed(e["diff"]) + r"\,{\scriptsize " + interval(e["lo"], e["hi"], sign=True) + "}")
        label = NAME[n] if n not in MAXENT else "Maxent " + NAME[n]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "tables" / "attacks.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


FAMILY_COLUMNS = ("aigc_short_zh", "maxent", "deepseek_only", "balanced", "balanced_large_aug")


def write_family_table(test: dict) -> None:
    fams = sorted((test[MAIN]["in_domain"].get("recall_by_family") or {}),
                  key=lambda f: (f in HELD_OUT, f.lower()))
    lines = [r"% Written by scripts/paper_numbers.py from results/v2/test.json. Do not edit by hand.",
             r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r"Family & AIGC & Maxent & \makecell{DeepSeek\\only} & Balanced & Main \\", r"\midrule"]
    for f in fams:
        label = f + (r"$^\dagger$" if f in HELD_OUT else "")
        cells = [pct((test[n]["in_domain"].get("recall_by_family") or {}).get(f)) for n in FAMILY_COLUMNS]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    lines.append(r"Mean & " + " & ".join(pct(test[n]["in_domain"]["mean_family_recall"]) for n in FAMILY_COLUMNS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "tables" / "families.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


FIGURE_ROWS = (MAIN, "maxent", "maxent_G1", "binoculars", "fast_detectgpt", "aigc_short_zh")  # bottom to top
FIGURE_LABELS = {MAIN: "Ours: fine-tuned", "maxent": "Ours: maxent", "maxent_G1": "Ours: maxent G1",
                 "binoculars": "Binoculars", "fast_detectgpt": "Fast-DetectGPT", "aigc_short_zh": "AIGC short"}


def write_flags_figure(test: dict, att: dict) -> None:
    """Share flagged without code-switching (hollow) and with it (filled): Q2's human and AI pairs,
    and Q4's plain and code-switched comments (paired)."""
    panels = []
    for title, xmax, get in (
            (r"Q2, human pairs\\(false positives)", None,
             lambda n: ((test[n]["forum"]["paired"].get("human") or {}).get("flagged_mono"),
                        (test[n]["forum"]["paired"].get("human") or {}).get("flagged_cs"))),
            (r"Q2, AI pairs\\(recall)", None,
             lambda n: ((test[n]["forum"]["paired"].get("ai") or {}).get("flagged_mono"),
                        (test[n]["forum"]["paired"].get("ai") or {}).get("flagged_cs"))),
            (r"Q4, AI comments\\(recall)", None, lambda n: (att[n]["cs"]["plain"], att[n]["cs"]["attacked"]))):
        pts = [(y, *get(n)) for y, n in enumerate(FIGURE_ROWS, start=1)]
        top = max(max(a, b) for _, a, b in pts)
        xmax = 10 * math.ceil(100 * top / 10 + 0.5) if top > 0.2 else 5 * math.ceil(100 * top / 5 + 0.5)
        panels.append((title, min(xmax, 100), pts))
    labels = ",".join("{" + FIGURE_LABELS[n] + "}" for n in FIGURE_ROWS)
    lines = [r"% Written by scripts/paper_numbers.py. Do not edit by hand.",
             r"\definecolor{vizMono}{HTML}{2A78D6}", r"\definecolor{vizCs}{HTML}{EB6834}",
             r"\definecolor{vizLink}{HTML}{B4B2AC}", r"\definecolor{vizGrid}{HTML}{E6E5E1}",
             r"\definecolor{vizAxis}{HTML}{8A8984}", r"\definecolor{vizText}{HTML}{0B0B0B}",
             r"\definecolor{vizMuted}{HTML}{52514E}", r"\begin{tikzpicture}", r"\begin{groupplot}[",
             r"  group style={group size=3 by 1, horizontal sep=0.6cm, yticklabels at=edge left},",
             r"  scale only axis, width=0.215\textwidth, height=2.3cm,",
             rf"  ymin=0.4, ymax={len(FIGURE_ROWS) + 0.6}, ytick={{1,...,{len(FIGURE_ROWS)}}}, yticklabels={{{labels}}},",
             r"  y tick label style={font=\footnotesize, text=vizText}, ytick style={draw=none},",
             r"  x tick label style={font=\footnotesize, text=vizMuted}, xlabel style={font=\footnotesize, text=vizMuted},",
             r"  title style={font=\small, text=vizText, align=center}, xlabel={Flagged as AI (\%)},",
             r"  axis line style={vizAxis}, xtick style={vizAxis}, xmajorgrids, grid style={vizGrid},", "]"]
    for title, xmax, pts in panels:
        lines.append(rf"\nextgroupplot[title={{{title}}}, xmin=0, xmax={xmax}]")
        for y, a, b in pts:
            lines.append(rf"\addplot[vizLink, line width=0.8pt, forget plot] coordinates {{({100 * a:.1f},{y}) ({100 * b:.1f},{y})}};")
        lines.append(r"\addplot[only marks, mark=o, mark size=1.8pt, draw=vizMono, line width=0.9pt] coordinates {"
                     + " ".join(f"({100 * a:.1f},{y})" for y, a, _ in pts) + "};")
        lines.append(r"\addplot[only marks, mark=*, mark size=1.8pt, fill=vizCs, draw=white, line width=0.3pt] coordinates {"
                     + " ".join(f"({100 * b:.1f},{y})" for y, _, b in pts) + "};")
    lines += [r"\end{groupplot}", r"\end{tikzpicture}"]
    (PAPER / "figures" / "flags.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- main

def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    test = (load(RES / "test.json") or {}).get("detectors")
    if not test:
        raise SystemExit("no results/v2/test.json")
    labels = read_jsonl(RES / "labels.jsonl")
    data = load(RES / "data.json") or {}
    choice = load(RES / "choice.json") or {}
    stats = compute_stats(labels, test, "--fresh" in argv)
    macros = {}
    for n in DETECTORS:
        if n in test:
            st = stats["in_domain"]["detectors"].get(n) or {}
            macros.update(detector_macros(n, test[n], load(RES / f"dev_{n}.json") or {}, st, stats["attacks"].get(n)))
    macros.update(pair_macros(stats))
    macros.update(data_macros(data, labels, test))
    macros.update(shared_data_macros())
    macros.update(probe_macros())
    macros.update(mechanism_macros())
    macros.update(choice_macros(choice))
    macros.update(error_macros(stats["errors"]))
    macros.update(platform_macros(stats))
    macros.update(forum_bound(test))
    bad_names = [k for k in macros if not k.isalpha()]
    if bad_names:
        raise SystemExit(f"macro names must be letters only: {bad_names[:5]}")
    lines = ["% Written by scripts/paper_numbers.py from results/v2/. Do not edit by hand.",
             "% Every number in the paper; rates are percentages without the % sign."]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (PAPER / "tables").mkdir(exist_ok=True)
    (PAPER / "figures").mkdir(exist_ok=True)
    write_data_table(data)
    write_main_table(test)
    write_attack_table(test, stats["attacks"])
    write_family_table(test)
    write_flags_figure(test, stats["attacks"])
    print(f"{len(macros)} macros -> paper/numbers.tex; tables and figure -> paper/tables/, paper/figures/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
