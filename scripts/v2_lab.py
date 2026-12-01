"""v2 detector (docs/v2_plan.md): train the variants on the v2 training split, choose one on dev by
the rule written in the plan, and score every variant and baseline once on every test set.

    python scripts/v2_lab.py --mix                 # the training mixes, counted (no training)
    python scripts/v2_lab.py --train VARIANT       # fine-tune one variant (GPU) -> models/v2/VARIANT/
    python scripts/v2_lab.py --maxent              # the course-method detector, its ablation and the probes (CPU)
    python scripts/v2_lab.py --dev                 # dev checks of every trained variant, and the choice
    python scripts/v2_lab.py --baselines           # the released detectors on dev (their thresholds)
    python scripts/v2_lab.py --final               # the one test run, every detector (refuses twice)
    python scripts/v2_lab.py --labels              # labels without text, for tables made from the saved scores

Variants: balanced, deepseek_only, balanced_ls (label smoothing 0.1). A fine-tuned model's score is
its logit margin (AI minus human), so that confident texts do not tie at a probability of 1.
The course-method detector (maxent: our numpy logistic regression on character n-grams, our trigram
LM's surprisals and code-switching features, scripts/our_detector.py) learns from the balanced
variant's texts; its ablation drops feature groups, and the shortcut probes see only length,
format or the share of English. Results in results/v2/, scores per text in results/v2/scores/.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from csdetect.evaluation.metrics import auroc  # noqa: E402
from csdetect.evaluation.stats import paired_decision_test, paired_score_test  # noqa: E402
from csdetect.io import read_jsonl, write_jsonl  # noqa: E402

V2 = REPO_ROOT / "data" / "processed" / "v2"
MODELS = REPO_ROOT / "models" / "v2"
RESULTS = REPO_ROOT / "results" / "v2"
SCORES = RESULTS / "scores"
HF = REPO_ROOT / "models" / "hf"
INIT = HF / "yuchuantian" / "AIGC_detector_zhv3short"
IN_DOMAIN = ("weibo", "reddit", "xhs", "lccc")
HELD_OUT = ("Claude", "Seed")
FPR, MAX_PLATFORM_FPR, MAX_GAP, TIE = 0.05, 0.08, 0.03, 0.005
CAP, MAX_SHARE = 4000, 0.25  # per platform and label at most CAP texts (code-switched at most half); no family above MAX_SHARE of a cell
SEED = 2026
EPOCHS, LR, BATCH, MAX_LEN = 3, 2e-5, 16, 160
VARIANTS = {"balanced": {"ai": "balanced", "smoothing": 0.0},
            "balanced_ls": {"ai": "balanced", "smoothing": 0.1},
            "deepseek_only": {"ai": "deepseek", "smoothing": 0.0},
            # iteration 2 (30 Nov, after the first dev round, before any test score; docs/v2_plan.md):
            # strip = the share of training texts shown without punctuation (fresh each epoch); large =
            # up to LARGE_CAP texts per platform and label, without the deepseek-only comparison's limit
            "balanced_aug": {"ai": "balanced", "smoothing": 0.0, "strip": 0.5},
            "balanced_large": {"ai": "balanced", "smoothing": 0.0, "large": True},
            "balanced_large_aug": {"ai": "balanced", "smoothing": 0.0, "large": True, "strip": 0.5}}
# the mean of the members' margins, each standardized on the dev texts
ENSEMBLES = {"ens_ft": ("balanced", "balanced_ls", "deepseek_only", "balanced_aug", "balanced_large", "balanced_large_aug")}
SIMPLER_FIRST = ("balanced", "balanced_ls", "balanced_aug", "balanced_large", "balanced_large_aug", "deepseek_only", "ens_ft")
LARGE_CAP = 8000
NEAR = 0.01  # iteration 2's rule: detection rates this close count as a tie
BASELINES = ("aigc_short_zh", "hc3_roberta_zh", "fast_detectgpt", "binoculars")
# The course-method detector (feature groups of scripts/our_detector.py: G1 character n-grams, G2 the
# trigram LM's surprisals, G3 code-switching features) and its ablation; then the shortcut probes
# (dev only: an AUROC above 0.6 would mean that the AI and human training texts differ in that alone).
MAXENT = {"maxent": ("G1", "G2", "G3"), "maxent_G1": ("G1",), "maxent_G1_G2": ("G1", "G2"), "maxent_G3": ("G3",)}
PROBES = {"probe_length": ("length",), "probe_format": ("format",), "probe_english_share": ("english_share",)}
L2_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
LM_PATH = REPO_ROOT / "models" / "trigram_kn.pkl"  # trained on lm_pool (run 1's posts outside every block)
SURPRISALS = V2 / "surprisal.jsonl"
# Robustness (added after the format probe's alarm on dev, before the test run): these detectors score
# the texts again without punctuation, symbols and spacing, to see how much they lean on format.
NOPUNCT = (*VARIANTS, *ENSEMBLES, *MAXENT, "aigc_short_zh", "hc3_roberta_zh")
_STRIPPED: dict = {}
FAMILY_RULES = (("claude", "Claude"), ("anthropic", "Claude"), ("doubao", "Seed"), ("bytedance", "Seed"),
                ("seed-2", "Seed"), ("seed (", "Seed"), ("deepseek", "DeepSeek"), ("qwen", "Qwen"),
                ("internlm", "InternLM"), ("gemma", "Gemma"), ("gemini", "Gemini"), ("glm", "GLM"), ("gpt", "GPT"),
                ("openai", "GPT"), ("kimi", "Kimi"), ("moonshot", "Kimi"), ("minimax", "MiniMax"), ("hy4", "Hunyuan"),
                ("hunyuan", "Hunyuan"), ("tencent", "Hunyuan"), ("llama", "Llama"), ("mistral", "Mistral"))


def family(r: dict) -> str:
    meta = r.get("meta") or {}
    for raw in (meta.get("family"), meta.get("model_family"), meta.get("model"), meta.get("generator"), r.get("generator")):
        low = str(raw or "").lower()
        for key, fam in FAMILY_RULES:
            if key in low:
                return fam
    return "unknown"


def platform(r: dict) -> str:
    return (r.get("meta") or {}).get("v2_platform", "?")


_ALL: list[dict] = []


def load(split: str | None = None) -> list[dict]:
    """records.jsonl, the OpenRouter texts (and their supplement) and C-ReD; ids are unique."""
    if not _ALL:
        rs = read_jsonl(V2 / "records.jsonl")
        for path in sorted(V2.glob("ai_openrouter*.jsonl")):
            rs += read_jsonl(path)
        if (V2 / "cred.jsonl").exists():
            rs += read_jsonl(V2 / "cred.jsonl")
        dup = [i for i, c in Counter(r["id"] for r in rs).items() if c > 1]
        if dup:
            raise SystemExit(f"{len(dup)} ids occur twice, e.g. {dup[:3]}")
        _ALL.extend(rs)
    return [r for r in _ALL if split is None or r["split"] == split]


# --------------------------------------------------------------------------- training mixes

def quotas(avail: dict[str, int], n: int) -> dict[str, int]:
    """``n`` texts over the families, as evenly as their counts allow, none above MAX_SHARE of n."""
    cap = max(1, int(MAX_SHARE * n))
    capped = {f: min(a, cap) for f, a in avail.items()}
    out, left = {}, n
    keys = sorted(capped, key=lambda f: (capped[f], f))
    for i, f in enumerate(keys):
        out[f] = min(capped[f], left // (len(keys) - i))
        left -= out[f]
    return out


def feasible(avail: dict[str, int], upper: int) -> int:
    """The largest n <= upper that ``quotas`` can fill."""
    n = upper
    while n > 0 and sum(quotas(avail, n).values()) < n:
        n -= 1
    return n


def cells(records: list[dict]) -> dict:
    """(platform, condition) -> {"human": [...], "ai": {family: [...]}} of the training families."""
    out = defaultdict(lambda: {"human": [], "ai": defaultdict(list)})
    for r in sorted(records, key=lambda r: r["id"]):
        if platform(r) not in IN_DOMAIN:
            continue
        cell = out[(platform(r), r["condition"])]
        if r["provenance"] == "human":
            cell["human"].append(r)
        elif family(r) not in HELD_OUT:
            cell["ai"][family(r)].append(r)
    return out


def cell_sizes(cs: dict, cap: int | None = None, match_deepseek: bool = True) -> dict:
    """Texts per label in each cell: at most ``cap`` per platform (the code-switched cell at most
    half of it), and no more than the human texts and the balanced AI texts (MAX_SHARE) can fill;
    with ``match_deepseek`` (the first round's variants), no more than the cell's DeepSeek texts
    either, so that the deepseek-only variant has the same sizes."""
    cap = CAP if cap is None else cap
    sizes = {}
    for p in IN_DOMAIN:
        used = 0
        for cond in ("cs", "mono"):
            c = cs.get((p, cond))
            if not c or not c["human"]:
                continue
            upper = min(len(c["human"]), (cap // 2) if cond == "cs" else cap - used)
            if match_deepseek:
                upper = min(upper, len(c["ai"].get("DeepSeek", [])))
            sizes[(p, cond)] = feasible({f: len(v) for f, v in c["ai"].items()}, upper)
            used += sizes[(p, cond)]
    return sizes


def training_mix(variant: str) -> list[dict]:
    """Every cell has as many AI as human texts; the human texts are the same for every variant.
    balanced: the AI texts of a cell spread over the training families (quotas); deepseek: all by
    DeepSeek models."""
    cs = cells(load("train"))
    large = VARIANTS[variant].get("large", False)
    sizes = cell_sizes(cs, LARGE_CAP, match_deepseek=False) if large else cell_sizes(cs)
    mix = []
    for (p, cond), n in sorted(sizes.items()):
        c = cs[(p, cond)]
        mix += random.Random(f"{SEED}|human|{p}|{cond}").sample(c["human"], n)
        if VARIANTS[variant]["ai"] == "deepseek":
            mix += random.Random(f"{SEED}|ai|{p}|{cond}|DeepSeek").sample(c["ai"]["DeepSeek"], n)
        else:
            for f, k in sorted(quotas({f: len(v) for f, v in c["ai"].items()}, n).items()):
                mix += random.Random(f"{SEED}|ai|{p}|{cond}|{f}").sample(c["ai"][f], k)
    random.Random(SEED).shuffle(mix)
    return mix


def describe_mix(mix: list[dict]) -> dict:
    ai = [r for r in mix if r["provenance"] == "ai"]
    hu = [r for r in mix if r["provenance"] == "human"]
    return {"n": len(mix), "ai": len(ai), "human": len(hu),
            "cells": {f"{p}/{c}": n for (p, c), n in sorted(Counter((platform(r), r["condition"]) for r in hu).items())},
            "ai_cells": {f"{p}/{c}": n for (p, c), n in sorted(Counter((platform(r), r["condition"]) for r in ai).items())},
            "ai_by_family": dict(Counter(family(r) for r in ai).most_common()),
            "ai_by_source": dict(Counter((r.get("meta") or {}).get("v2_pool", "?") for r in ai).most_common()),
            "deepseek_share_ai": round(sum(family(r) == "DeepSeek" for r in ai) / max(1, len(ai)), 3)}


# --------------------------------------------------------------------------- models and scores

def device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def train(variant: str) -> dict:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    if device() != "cuda":
        raise SystemExit("training needs the GPU (is the laptop on AC power?)")
    cfg = VARIANTS[variant]
    mix = training_mix(variant)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    tok = AutoTokenizer.from_pretrained(str(INIT))
    model = AutoModelForSequenceClassification.from_pretrained(str(INIT), num_labels=2).cuda()
    texts = [r["text"] for r in mix]
    labels = [1 if r["provenance"] == "ai" else 0 for r in mix]
    strip = cfg.get("strip", 0.0)  # share of texts shown without punctuation, drawn afresh for every batch
    bare = [(x["text"] or r["text"]) for r, x in zip(mix, without_punctuation(mix, keep_empty=True))] if strip else texts
    aug_rng = random.Random(SEED + 1)  # its own generator: the order of the texts stays that of the other variants
    order = list(range(len(mix)))
    steps = EPOCHS * math.ceil(len(order) / BATCH)
    optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(optim, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    curve, running, step, t0 = [], 0.0, 0, time.time()
    for _ in range(EPOCHS):
        rng.shuffle(order)
        for start in range(0, len(order), BATCH):
            idx = order[start:start + BATCH]
            batch = [bare[i] if strip and aug_rng.random() < strip else texts[i] for i in idx]
            enc = tok(batch, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to("cuda")
            y = torch.tensor([labels[i] for i in idx], device="cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**enc).logits
            loss = F.cross_entropy(logits.float(), y, label_smoothing=cfg["smoothing"])
            optim.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            sched.step()
            step += 1
            running += loss.item()
            if step % 250 == 0:
                curve.append({"step": step, "loss": round(running / 250, 4)})
                running = 0.0
                print(f"{variant}: step {step}/{steps}, loss {curve[-1]['loss']}, {time.time() - t0:.0f}s", flush=True)
    model.eval()
    out = MODELS / variant
    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    for stale in SCORES.glob(f"*_{variant}.jsonl"):
        stale.unlink()
    info = {"variant": variant, **cfg, "init": str(INIT.relative_to(REPO_ROOT)), "epochs": EPOCHS, "lr": LR,
            "batch": BATCH, "max_len": MAX_LEN, "seed": SEED, "steps": steps, "seconds": round(time.time() - t0),
            "date": time.strftime("%Y-%m-%d %H:%M"), "mix": describe_mix(mix), "loss_curve": curve}
    (out / "v2_training.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return info


def finetuned_scorer(path: Path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev_ = device()
    tok = AutoTokenizer.from_pretrained(str(path))
    model = AutoModelForSequenceClassification.from_pretrained(str(path)).to(dev_).eval()

    def score(texts: list[str]) -> list[float]:
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.zeros(len(texts))
        with torch.no_grad():
            for start in range(0, len(order), 64):
                idx = order[start:start + 64]
                enc = tok([texts[i] for i in idx], truncation=True, max_length=MAX_LEN, padding=True,
                          return_tensors="pt").to(dev_)
                with torch.autocast(dev_, dtype=torch.float16, enabled=dev_ == "cuda"):
                    logits = model(**enc).logits.float()
                out[idx] = (logits[:, 1] - logits[:, 0]).cpu().numpy()
        return out.tolist()
    return score


def baseline_scorer(name: str):
    def local(repo):
        return str(HF / repo) if (HF / repo / "config.json").exists() else repo

    def score(texts: list[str]) -> list[float | None]:
        if name in ("aigc_short_zh", "hc3_roberta_zh"):
            from csdetect.offtheshelf.classifiers import classifier_scores
            return classifier_scores(texts, name)
        from csdetect.offtheshelf import zero_shot as zs
        base, instruct = local("Qwen/Qwen2.5-1.5B"), local("Qwen/Qwen2.5-1.5B-Instruct")
        try:
            if name == "fast_detectgpt":
                return zs.fast_detectgpt_scores(texts, model_id=base)
            return zs.binoculars_scores(texts, first_model=base, second_model=instruct)
        finally:
            zs.unload_all()
    return score


def with_tokens(r: dict) -> dict:
    """``r``, or a copy with the tokens of its text if it has none."""
    if r.get("tokens"):
        return r
    from csdetect.data.tokenizer import tokenize
    return {**r, "tokens": tokenize(r["text"])}


def surprisals_for(records: list[dict]) -> dict[str, list[float]]:
    """Per-token surprisals under our trigram LM, by text id (cached in data/processed/v2/)."""
    have = {r["id"]: r["surprisals"] for r in read_jsonl(SURPRISALS)} if SURPRISALS.exists() else {}
    todo = [r for r in records if r["id"] not in have]
    if todo:
        from csdetect.lm.trigram import TrigramLM
        t0 = time.time()
        lm = TrigramLM.load(LM_PATH)
        new = [{"id": r["id"], "surprisals": [round(x, 4) for x in lm.surprisals(with_tokens(r)["tokens"])]} for r in todo]
        with open(SURPRISALS, "a", encoding="utf-8") as f:
            for row in new:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        have.update({row["id"]: row["surprisals"] for row in new})
        print(f"  surprisals of {len(todo)} texts in {time.time() - t0:.0f}s", flush=True)
    return have


def margin(model, X) -> np.ndarray:
    """The logistic regression's log-odds of AI (no ties at a probability of 1)."""
    return np.asarray(X @ model.coef_ + model.intercept_, dtype=float).ravel()


def maxent_scorer(name: str):
    import pickle
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import our_detector  # noqa: F401 - the pickled Featurizer's class

    with open(MODELS / "maxent" / f"{name}.pkl", "rb") as f:
        saved = pickle.load(f)

    def score(records: list[dict]) -> list[float]:
        rs = [with_tokens(r) for r in records]
        saved["featurizer"].surprisals = surprisals_for(rs)
        return margin(saved["model"], saved["featurizer"].transform(rs)).tolist()
    return score


def train_maxent() -> dict:
    """Every configuration of MAXENT and PROBES on the balanced variant's training texts; the L2
    strength of each is chosen by the mean family AUROC on dev (the choice rule's measure)."""
    import pickle
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from our_detector import Featurizer

    from csdetect.detector.classifier import LogisticRegression

    mix = [with_tokens(r) for r in training_mix("balanced")]
    dev = [with_tokens(r) for r in load("dev") if platform(r) in IN_DOMAIN]
    surprisals = surprisals_for(mix + dev)
    y = [1 if is_ai(r) else 0 for r in mix]
    (MODELS / "maxent").mkdir(parents=True, exist_ok=True)
    SCORES.mkdir(parents=True, exist_ok=True)
    info = {"train": len(mix), "dev": len(dev), "l2_grid": L2_GRID, "lm": str(LM_PATH.relative_to(REPO_ROOT)), "configs": {}}
    for name, groups in {**MAXENT, **PROBES}.items():
        t0 = time.time()
        featurizer = Featurizer(groups, surprisals).fit(mix)
        X, X_dev = featurizer.transform(mix), featurizer.transform(dev)
        by_l2, best = {}, None
        for l2 in L2_GRID:
            model = LogisticRegression(l2=l2, max_iter=500).fit(X, y)
            s = margin(model, X_dev)
            fam = in_domain(dev, s, float("inf"))["auroc_by_family"]
            value = float(np.mean([v for v in fam.values() if v is not None]))
            by_l2[str(l2)] = round(value, 4)
            if best is None or value > best[0]:
                best = (value, l2, model, s)
        _, l2, model, s = best
        featurizer.surprisals = None  # the cache stays in data/; the model file keeps only what it learned
        with open(MODELS / "maxent" / f"{name}.pkl", "wb") as f:
            pickle.dump({"featurizer": featurizer, "model": model, "l2": l2, "groups": groups}, f)
        write_jsonl(({"id": r["id"], "score": round(float(v), 6)} for r, v in zip(dev, s)), SCORES / f"dev_{name}.jsonl")
        info["configs"][name] = {"groups": list(groups), "l2": l2, "dev_mean_family_auroc_by_l2": by_l2,
                                 "features": int(X.shape[1]), "seconds": round(time.time() - t0)}
        print(f"  {name}: l2={l2}, dev mean family AUROC {by_l2[str(l2)]}, {X.shape[1]} features", flush=True)
    info["date"] = time.strftime("%Y-%m-%d %H:%M")
    (MODELS / "maxent" / "training.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def scorer_for(name: str):
    """A function from records to scores."""
    if name in MAXENT or name in PROBES:
        return maxent_scorer(name)
    by_text = finetuned_scorer(MODELS / name) if name in VARIANTS else baseline_scorer(name)
    return lambda records: by_text([r["text"] for r in records])


def ensemble_scores(name: str, split: str, records: list[dict]) -> np.ndarray:
    """The mean of the members' margins, each standardized by its mean and spread on the dev texts."""
    dev = [r for r in load("dev") if platform(r) in IN_DOMAIN]
    z = []
    for member in ENSEMBLES[name]:
        d = scores(member, "dev", dev)
        mu, sd = float(np.nanmean(d)), float(np.nanstd(d)) or 1.0
        z.append((scores(member, split, records) - mu) / sd)
    return np.mean(z, axis=0)


def scores(name: str, split: str, records: list[dict]) -> np.ndarray:
    """Scores of ``records`` (NaN where a detector gives none), cached by text id."""
    if name in ENSEMBLES:
        return ensemble_scores(name, split, records)
    path = SCORES / f"{split}_{name}.jsonl"
    have = {r["id"]: r["score"] for r in read_jsonl(path)} if path.exists() else {}
    todo = [r for r in records if r["id"] not in have]
    if todo:
        t0 = time.time()
        new = scorer_for(name)(todo)
        for r, s in zip(todo, new):
            have[r["id"]] = None if s is None or not np.isfinite(s) else round(float(s), 6)
        SCORES.mkdir(parents=True, exist_ok=True)
        write_jsonl(({"id": i, "score": s} for i, s in have.items()), path)
        print(f"  scored {len(todo)} {split} texts with {name} in {time.time() - t0:.0f}s", flush=True)
    return np.array([np.nan if have[r["id"]] is None else have[r["id"]] for r in records], dtype=float)


# --------------------------------------------------------------------------- measures

def vals(records, s, keep) -> np.ndarray:
    x = np.array([v for r, v in zip(records, s) if keep(r)], dtype=float)
    return x[~np.isnan(x)]


def au(ai, human) -> float | None:
    if len(ai) == 0 or len(human) == 0:
        return None
    return round(float(auroc(list(ai) + list(human), ["ai"] * len(ai) + ["human"] * len(human))), 4)


def rate(x, t) -> float | None:
    return round(float(np.mean(np.asarray(x) >= t)), 4) if len(x) else None


def is_ai(r):
    return r["provenance"] == "ai"


def is_human(r):
    return r["provenance"] == "human"


def balanced_threshold(human_by_platform: dict[str, np.ndarray], fpr: float = FPR) -> float:
    """The lowest score that flags at most a share ``fpr`` of human texts, each platform weighted
    equally (a text is flagged when its score is at least the threshold)."""
    s, w = [], []
    for arr in human_by_platform.values():
        s += list(arr)
        w += [1.0 / (len(arr) * len(human_by_platform))] * len(arr)
    order = np.argsort(s)[::-1]
    s, w = np.asarray(s)[order], np.asarray(w)[order]
    k = int(np.searchsorted(np.cumsum(w), fpr + 1e-12, side="right"))  # the k highest are flagged
    return float(np.nextafter(s[k], np.inf)) if k < len(s) else float(s[-1])


def in_domain(rs: list[dict], s: np.ndarray, t: float) -> dict:
    fams = sorted({family(r) for r in rs if is_ai(r)})
    h_all = vals(rs, s, is_human)
    out = {
        "threshold": t,
        "n": {"human": int(len(h_all)), "ai": int(len(vals(rs, s, is_ai)))},
        "auroc": au(vals(rs, s, is_ai), h_all),
        "auroc_by_platform": {p: au(vals(rs, s, lambda r: is_ai(r) and platform(r) == p),
                                    vals(rs, s, lambda r: is_human(r) and platform(r) == p)) for p in IN_DOMAIN},
        "auroc_by_family": {f: au(vals(rs, s, lambda r: is_ai(r) and family(r) == f), h_all) for f in fams},
        "recall_by_platform": {p: rate(vals(rs, s, lambda r: is_ai(r) and platform(r) == p), t) for p in IN_DOMAIN},
        "recall_by_family": {f: rate(vals(rs, s, lambda r: is_ai(r) and family(r) == f), t) for f in fams},
        "fpr_by_platform": {p: rate(vals(rs, s, lambda r: is_human(r) and platform(r) == p), t) for p in IN_DOMAIN},
        "fpr_cs": rate(vals(rs, s, lambda r: is_human(r) and r.get("condition") == "cs"), t),
        "fpr_mono": rate(vals(rs, s, lambda r: is_human(r) and r.get("condition") == "mono"), t),
        "recall_cs": rate(vals(rs, s, lambda r: is_ai(r) and r.get("condition") == "cs"), t),
        "recall_mono": rate(vals(rs, s, lambda r: is_ai(r) and r.get("condition") == "mono"), t),
    }
    # iteration 2's panel: not only the ranking (AUROC) but the decisions at the threshold
    r_all, f_all = rate(vals(rs, s, is_ai), t), rate(vals(rs, s, is_human), t)
    out.update(recall=r_all, fpr=f_all)
    if r_all is not None and f_all is not None:
        n_ai, n_h = out["n"]["ai"], out["n"]["human"]
        prec = r_all / (r_all + f_all) if r_all + f_all else 0.0  # as many AI as human texts
        out.update(balanced_accuracy=round((r_all + 1 - f_all) / 2, 4), precision_balanced=round(prec, 4),
                   f1_balanced=round(2 * prec * r_all / (prec + r_all), 4) if prec + r_all else 0.0,
                   accuracy=round((r_all * n_ai + (1 - f_all) * n_h) / (n_ai + n_h), 4))
    fam_rec = [v for v in out["recall_by_family"].values() if v is not None]
    plat_au = [v for v in out["auroc_by_platform"].values() if v is not None]
    out["mean_family_recall"] = round(float(np.mean(fam_rec)), 4) if fam_rec else None
    out["worst_family_recall"] = min(fam_rec) if fam_rec else None
    out["worst_platform_auroc"] = min(plat_au) if plat_au else None
    if any(family(r) in HELD_OUT for r in rs if is_ai(r)):
        for name, keep in (("seen", lambda r: is_ai(r) and family(r) not in HELD_OUT),
                           ("held_out", lambda r: is_ai(r) and family(r) in HELD_OUT)):
            out[f"auroc_{name}"] = au(vals(rs, s, keep), h_all)
            out[f"recall_{name}"] = rate(vals(rs, s, keep), t)
        out["recall_by_platform_family"] = {
            f"{p}/{f}": rate(vals(rs, s, lambda r: is_ai(r) and platform(r) == p and family(r) == f), t)
            for p in IN_DOMAIN for f in fams if any(is_ai(r) and platform(r) == p and family(r) == f for r in rs)}
    return out


def without_punctuation(records: list[dict], keep_empty: bool = False) -> list[dict]:
    """Copies of ``records`` without punctuation, symbols and spacing (features.strip_punctuation,
    as in run 2's -nopunct configurations), under new ids; texts left empty are dropped (or kept
    empty with ``keep_empty``, so that the output lines up with the input)."""
    from csdetect.detector.features import strip_punctuation

    out = []
    for r in records:
        r = with_tokens(r)
        text, tokens, _ = strip_punctuation(r["text"], r["tokens"])
        if (text and tokens) or keep_empty:
            out.append({**r, "id": r["id"] + "#nopunct", "text": text, "tokens": tokens})
    return out


def nopunct_measures(name: str, split: str, rs: list[dict], t: float) -> dict:
    """The robustness check: ``rs`` scored again without punctuation, at the threshold ``t`` of the
    texts as they are."""
    key = (split, len(rs), rs[0]["id"] if rs else "")
    if key not in _STRIPPED:
        _STRIPPED[key] = without_punctuation(rs)
    stripped = _STRIPPED[key]
    s = scores(name, f"{split}_nopunct", stripped)
    return {"n": len(stripped), "auroc": au(vals(stripped, s, is_ai), vals(stripped, s, is_human)),
            "auroc_by_platform": {p: au(vals(stripped, s, lambda r: is_ai(r) and platform(r) == p),
                                        vals(stripped, s, lambda r: is_human(r) and platform(r) == p))
                                  for p in IN_DOMAIN},
            "fpr": rate(vals(stripped, s, is_human), t), "recall": rate(vals(stripped, s, is_ai), t)}


def dev_report(name: str) -> dict:
    dev = [r for r in load("dev") if platform(r) in IN_DOMAIN]
    s = scores(name, "dev", dev)
    t = balanced_threshold({p: vals(dev, s, lambda r: is_human(r) and platform(r) == p) for p in IN_DOMAIN})
    out = {"detector": name, **in_domain(dev, s, t)}
    fam = [v for v in out["auroc_by_family"].values() if v is not None]
    out["mean_family_auroc"] = round(float(np.mean(fam)), 4)
    out["meets_conditions"] = bool(max(v for v in out["fpr_by_platform"].values() if v is not None) <= MAX_PLATFORM_FPR
                                   and abs(out["fpr_cs"] - out["fpr_mono"]) <= MAX_GAP)
    # a stricter operating point: the score that flags 1% of the dev human texts
    t1 = balanced_threshold({p: vals(dev, s, lambda r: is_human(r) and platform(r) == p) for p in IN_DOMAIN}, 0.01)
    out.update(threshold_1pct=t1, recall_1pct=rate(vals(dev, s, is_ai), t1), fpr_1pct=rate(vals(dev, s, is_human), t1))
    if name in NOPUNCT:
        out["nopunct"] = nopunct_measures(name, "dev", dev, t)
    (RESULTS / f"dev_{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def choose(results: dict[str, dict]) -> dict:
    """Iteration 2's rule (docs/v2_plan.md): among the variants that meet the conditions, the highest
    mean family recall at the dev threshold (the detection rate when 5% of human texts are flagged,
    each AI family weighted equally); rates within NEAR of the best are a tie, broken by the mean
    family AUROC (a difference under TIE counts as none), then by simplicity (SIMPLER_FIRST)."""
    order = [v for v in SIMPLER_FIRST if v in results]
    eligible = [v for v in order if results[v]["meets_conditions"]]
    pool = eligible or order
    best = max(results[v]["mean_family_recall"] for v in pool)
    near = [v for v in pool if results[v]["mean_family_recall"] >= best - NEAR]
    best_auroc = max(results[v]["mean_family_auroc"] for v in near)
    chosen = next(v for v in near if results[v]["mean_family_auroc"] >= best_auroc - TIE)
    return {"chosen": chosen, "eligible": eligible, "date": time.strftime("%Y-%m-%d %H:%M"),
            "mean_family_recall": {v: r["mean_family_recall"] for v, r in results.items()},
            "mean_family_auroc": {v: r["mean_family_auroc"] for v, r in results.items()},
            "thresholds": {v: r["threshold"] for v, r in results.items()},
            "rule": "docs/v2_plan.md, iteration 2: at the dev threshold (5% of dev human texts, platforms weighted "
                    "equally) every platform's FPR <= 8% and |FPR cs - FPR mono| <= 3 points; then the highest mean "
                    "family recall at that threshold; within 1 point, the higher mean family AUROC; within 0.005, "
                    "the simpler variant"}


# --------------------------------------------------------------------------- the one test run

def paired(rs: list[dict], x: np.ndarray, t: float) -> dict:
    """Q2 on the forum sentences: the same content with and without English. Human: a person's
    code-switched sentence against its Chinese translation; AI: an AI sentence against its
    Chinese-only rewrite. Wilcoxon on the scores, McNemar on the flags at the dev threshold."""
    by_group = defaultdict(dict)
    for r, v in zip(rs, x):
        by_group[r["meta"]["v2_group"]][(r["provenance"], r.get("version"))] = v
    out = {}
    for who, cs_v, mono_v in (("human", "original", "translation"), ("ai", "topic", "mono_rewrite")):
        pairs = np.array([(g[(who, cs_v)], g[(who, mono_v)]) for g in by_group.values()
                          if (who, cs_v) in g and (who, mono_v) in g
                          and not np.isnan(g[(who, cs_v)]) and not np.isnan(g[(who, mono_v)])])
        if len(pairs) == 0:
            continue
        cs, mono = pairs[:, 0], pairs[:, 1]
        st, dt = paired_score_test(cs, mono), paired_decision_test(cs >= t, mono >= t)
        out[who] = {"n": int(len(pairs)), "share_cs_lower": round(float(np.mean(cs < mono)), 4),
                    "median_difference": round(st["median_difference"], 4), "rank_biserial": round(st["rank_biserial"], 4),
                    "p_value": st["p_value"], "flagged_cs": round(dt["rate_cs"], 4), "flagged_mono": round(dt["rate_mono"], 4),
                    "flagged_p_value": dt["p_value"]}
    return out


def test_report(name: str, test: list[dict], t: float) -> dict:
    s = scores(name, "test", test)
    by = defaultdict(list)
    for i, r in enumerate(test):
        by[platform(r)].append(i)

    def part(p):
        return [test[i] for i in by[p]], s[by[p]]

    ind = [i for p in IN_DOMAIN for i in by[p]]
    out = {"threshold": t, "in_domain": in_domain([test[i] for i in ind], s[ind], t)}
    if name in NOPUNCT:
        out["in_domain_nopunct"] = nopunct_measures(name, "test", [test[i] for i in ind], t)
    rs, x = part("douban")
    hs = vals(rs, x, is_human)
    out["douban"] = {
        "auroc": au(vals(rs, x, is_ai), hs),
        "auroc_cs": au(vals(rs, x, lambda r: is_ai(r) and r["condition"] == "cs"),
                       vals(rs, x, lambda r: is_human(r) and r["condition"] == "cs")),
        "auroc_mono": au(vals(rs, x, lambda r: is_ai(r) and r["condition"] == "mono"),
                         vals(rs, x, lambda r: is_human(r) and r["condition"] == "mono")),
        "fpr": rate(hs, t), "fpr_cs": rate(vals(rs, x, lambda r: is_human(r) and r["condition"] == "cs"), t),
        "fpr_mono": rate(vals(rs, x, lambda r: is_human(r) and r["condition"] == "mono"), t),
        "recall": rate(vals(rs, x, is_ai), t),
        "recall_by_family": {f: rate(vals(rs, x, lambda r: is_ai(r) and family(r) == f), t)
                             for f in sorted({family(r) for r in rs if is_ai(r)})}}
    rs, x = part("forum")
    out["forum"] = {
        "auroc_cs": au(vals(rs, x, lambda r: is_ai(r) and r.get("version") == "topic"),
                       vals(rs, x, lambda r: is_human(r) and r.get("version") == "original")),
        "auroc_mono": au(vals(rs, x, lambda r: is_ai(r) and r.get("version") == "mono_rewrite"),
                         vals(rs, x, lambda r: is_human(r) and r.get("version") == "control")),
        "flagged": {f"{r0}/{v}": rate(vals(rs, x, lambda r: r["provenance"] == r0 and r.get("version") == v), t)
                    for r0, v in sorted({(r["provenance"], r.get("version")) for r in rs})},
        "paired": paired(rs, x, t)}
    rs, x = part("cred")
    out["cred"] = {"auroc": au(vals(rs, x, is_ai), vals(rs, x, is_human)), "by_domain": {}}
    for d in sorted({r["meta"]["domain"] for r in rs}):
        hs = vals(rs, x, lambda r: is_human(r) and r["meta"]["domain"] == d)
        gens = sorted({r["meta"]["generator"] for r in rs if is_ai(r) and r["meta"]["domain"] == d})
        out["cred"]["by_domain"][d] = {
            "auroc": au(vals(rs, x, lambda r: is_ai(r) and r["meta"]["domain"] == d), hs), "fpr": rate(hs, t),
            "recall": rate(vals(rs, x, lambda r: is_ai(r) and r["meta"]["domain"] == d), t),
            "auroc_by_generator": {g: au(vals(rs, x, lambda r: r["meta"]["domain"] == d and r["meta"]["generator"] == g), hs)
                                   for g in gens}}
    rs, x = part("attack")
    conds = sorted({r.get("attack_condition") for r in rs})
    out["attack"] = {"flagged": {c: rate(vals(rs, x, lambda r: r.get("attack_condition") == c), t) for c in conds},
                     "flagged_by_family": {f"{c}/{f}": rate(vals(rs, x, lambda r: r.get("attack_condition") == c
                                                                and family(r) == f), t)
                                           for c in conds for f in sorted({family(r) for r in rs})
                                           if any(r.get("attack_condition") == c and family(r) == f for r in rs)}}
    out["missing_scores"] = int(np.isnan(s).sum())
    return out


def final() -> dict:
    out_path = RESULTS / "test.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists: the v2 test sets are scored once.")
    choice_path = RESULTS / "choice.json"
    if not choice_path.exists():
        raise SystemExit("no results/v2/choice.json: run --dev first")
    choice = json.loads(choice_path.read_text(encoding="utf-8"))
    names = ([v for v in VARIANTS if (MODELS / v).exists()]
             + [e for e in ENSEMBLES if (RESULTS / f"dev_{e}.json").exists()]
             + [m for m in MAXENT if (MODELS / "maxent" / f"{m}.pkl").exists()]
             + [b for b in BASELINES if (RESULTS / f"dev_{b}.json").exists()])
    missing = [n for n in names if not (RESULTS / f"dev_{n}.json").exists()]
    if missing:
        raise SystemExit(f"no dev threshold for {missing}")
    test = load("test")
    report = {"chosen": choice["chosen"], "date": time.strftime("%Y-%m-%d %H:%M"), "detectors": {}}
    for name in names:
        dev = json.loads((RESULTS / f"dev_{name}.json").read_text(encoding="utf-8"))
        report["detectors"][name] = test_report(name, test, dev["threshold"])
        if dev.get("threshold_1pct") is not None:  # the stricter operating point, on the four platforms' test texts
            ind = [r for r in test if platform(r) in IN_DOMAIN]
            s = scores(name, "test", ind)
            report["detectors"][name]["in_domain"].update(
                threshold_1pct=dev["threshold_1pct"], recall_1pct=rate(vals(ind, s, is_ai), dev["threshold_1pct"]),
                fpr_1pct=rate(vals(ind, s, is_human), dev["threshold_1pct"]))
    out_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def export_labels() -> int:
    """results/v2/labels.jsonl: for every dev and test text, what the measures need and no text, so
    that tables, intervals and figures can be made from the saved scores without the data (``chars``:
    the length of the normalized text; ``pool``: where the text came from, see v2_build.py)."""
    rows = []
    for r in load():
        if r["split"] == "train":
            continue
        meta = r.get("meta") or {}
        rows.append({"id": r["id"], "split": r["split"], "platform": platform(r), "provenance": r["provenance"],
                     "condition": r.get("condition"), "family": family(r) if is_ai(r) else None,
                     "version": r.get("version"), "attack_condition": r.get("attack_condition"),
                     "group": meta.get("v2_group") or r.get("group_id"), "domain": meta.get("domain"),
                     "generator": meta.get("generator") if platform(r) == "cred" else None,
                     "chars": len(r["text"]), "pool": meta.get("v2_pool")})
    write_jsonl(rows, RESULTS / "labels.jsonl")
    return len(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mix", action="store_true")
    ap.add_argument("--train", choices=sorted(VARIANTS))
    ap.add_argument("--maxent", action="store_true")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--labels", action="store_true", help="results/v2/labels.jsonl (no text) for the dev and test texts")
    args = ap.parse_args(argv)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.labels:
        print(export_labels(), "labels -> results/v2/labels.jsonl")
    if args.mix:
        for v in VARIANTS:
            print(v, json.dumps(describe_mix(training_mix(v)), ensure_ascii=False))
    if args.train:
        info = train(args.train)
        print(json.dumps({k: info[k] for k in ("variant", "steps", "seconds")} | {"mix": info["mix"]["cells"]}))
    if args.maxent:
        train_maxent()
        for name in (*MAXENT, *PROBES):
            r = dev_report(name)
            print(name, json.dumps({k: r[k] for k in ("mean_family_auroc", "auroc_by_platform", "fpr_by_platform",
                                                      "fpr_cs", "fpr_mono")}), flush=True)
    if args.dev:
        results = {v: dev_report(v) for v in VARIANTS if (MODELS / v).exists()}
        for e, members in ENSEMBLES.items():
            if all(m in results for m in members):
                results[e] = dev_report(e)
        for v, r in results.items():
            print(v, json.dumps({k: r[k] for k in ("mean_family_recall", "mean_family_auroc", "worst_family_recall",
                                                   "recall_1pct", "balanced_accuracy", "fpr_by_platform", "fpr_cs",
                                                   "fpr_mono", "meets_conditions")}), flush=True)
        if results:
            choice = choose(results)
            (RESULTS / "choice.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
            print("choice:", choice["chosen"], "eligible:", choice["eligible"])
    if args.baselines:
        for b in BASELINES:
            r = dev_report(b)
            print(b, json.dumps({k: r[k] for k in ("mean_family_auroc", "auroc_by_platform", "fpr_by_platform",
                                                   "fpr_cs", "fpr_mono")}), flush=True)
    if args.final:
        report = final()
        for name, r in report["detectors"].items():
            print(name, json.dumps({"auroc": r["in_domain"]["auroc"], "held_out": r["in_domain"].get("auroc_held_out"),
                                    "douban": r["douban"]["auroc"], "cred": r["cred"]["auroc"],
                                    "fpr": r["in_domain"]["fpr_by_platform"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
