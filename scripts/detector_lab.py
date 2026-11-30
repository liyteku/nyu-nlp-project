"""Detector lab (run 2, development only): train detector variants and run each through one
fixed battery of checks, none of which touches the test split.

    python scripts/detector_lab.py --variant maxent_cs           # one variant
    python scripts/detector_lab.py --list                        # the variants
    python scripts/detector_lab.py --scores --variant <saved>    # its dev scores, for scripts/evaluate.py
    python scripts/detector_lab.py --final --variant <frozen>    # final run only (scripts/final_run.py)

With --final, the frozen variant runs the same checks on the test halves (Block A and B test,
Q4's fold 1, LCCC's test replies, RedNote and DMSC test; not ASCEND, a dev check), at the
threshold that flags 5% of the dev human Chinese-only posts, into results/tables/test_lab.json,
and writes its dev and test scores to results/scores/lab_<variant>.jsonl for evaluate.py.

The battery (docs/detector_iterations.md says why each check is there):

  auroc_cs, auroc_mono      human against DeepSeek posts of the Block A dev split
  fpr_cs_at_mono            false positives on the human code-switched dev posts at the threshold that
                            flags 5% of the human Chinese-only dev posts: fairness to bilingual writers
  recall_cs_at_mono         AI code-switched dev posts caught at that threshold
  unseen                    AUROC on run 1's dev posts of each local model (never seen in training)
                            against the human code-switched dev posts
  q4                        the attack comments of fold 0 (fold 1 is kept for reporting): flag rates of
                            plain, cs, syn and swap at the same threshold, all generators and DeepSeek
                            alone, and the two attack gaps (plain - cs, syn - swap)
  block_b                   Block B dev: AUROC of human against AI sentences, and the median score shift
                            when the same content is code-switched (human and AI pairs)
  ascend_fpr                share of ASCEND's code-switched utterances flagged at the threshold (once
                            data/raw/ascend/ exists): natural speech by bilingual people
  comments                  human Weibo replies (LCCC): FPR at the threshold, and AUROC of the Q4 plain
                            and cs comments (all generators; Gemma alone) against them
  rednote                   RedNote-Vibe dev chunks (Xiaohongshu; scripts/extra_corpora.py): FPR on the
                            human chunks at the threshold, AUROC of the AI chunks of 17 LLMs against them,
                            for the families a variant may train on and for Claude and Gemini, which no
                            variant trains on, and per model
  dmsc                      Douban movie reviews (dev half, human only): FPR at the threshold, cs and mono
  humanize, humanize_gemma  fold 0's plain comments rewritten by DeepSeek (and by Gemma, which no variant
                            has seen) to read as if a person typed them (scripts/humanize_attack.py): flag
                            rates of each plain comment and its rewrite,
                            and AUROC of the rewrites against the human comments

Fine-tuned variants can be saved (--save, to models/lab/<variant>/) and scored again later on a
battery that has grown (--rescore), without training them again.

Results: results/tables/lab/<variant>.json, and one row in docs/detector_iterations.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from csdetect.data.candidates import cs_level  # noqa: E402
from csdetect.data.normalize import normalize  # noqa: E402
from csdetect.data.tokenizer import tokenize  # noqa: E402
from csdetect.evaluation.metrics import auroc, threshold_at_fpr  # noqa: E402
from csdetect.io import read_jsonl  # noqa: E402
from csdetect.lm.trigram import TrigramLM  # noqa: E402
from csdetect.schema import detector_input  # noqa: E402
from extra_corpora import HELD_OUT_FAMILIES  # noqa: E402

PROCESSED = REPO_ROOT / "data" / "processed"
EXTRA = PROCESSED / "extra"
RUN1 = REPO_ROOT / "data" / "archive" / "run1_local" / "processed"
LAB = REPO_ROOT / "results" / "tables" / "lab"
SAVED = REPO_ROOT / "models" / "lab"
LOG = REPO_ROOT / "docs" / "detector_iterations.md"
CONFIG = json.loads((REPO_ROOT / "configs" / "generation.json").read_text(encoding="utf-8"))
MAIN = set(CONFIG["generators"])
FPR = 0.05


# --------------------------------------------------------------------------- data

def block(prefix: str, name: str, split: str) -> list[dict]:
    path = PROCESSED / f"{prefix}_{name}_{split}.jsonl"
    return read_jsonl(path) if path.exists() else []


def main_ai(r: dict) -> bool:
    return r["provenance"] == "human" or r["meta"]["model"] in MAIN


def training_records(conditions=("cs",), extra=False, run1=False, comments=False, human_cs=False,
                     rednote=False, reviews=False) -> list[dict]:
    """Block A train: human originals and run 2's AI topic texts of the given conditions; with
    ``extra``, also the extra pool (scripts/extra_pool.py); with ``run1``, also run 1's AI texts
    of the same training groups (Qwen3.5-4B and InternLM3-8B), for more than one generator; with
    ``comments``, also the comment pool (scripts/comment_pool.py), or with ``comments="plain"``
    the pool without its code-switched AI replies; with ``human_cs``, the other ~10K human
    code-switched Weibo posts (scripts/extra_pool.py human-cs), to balance English between classes;
    with ``rednote``, the train split of RedNote-Vibe (scripts/extra_corpora.py): the AI chunks of
    the families outside HELD_OUT_FAMILIES and, with ``rednote="balanced"``, as many human chunks
    of each condition as there are AI chunks (``rednote=True``: every human train chunk); with
    ``reviews``, the review pool (scripts/review_pool.py): Douban reviews, human and DeepSeek's."""
    records = [r for r in block("block", "a", "train") + block("ai_block", "a", "train") if main_ai(r)]
    if extra:
        for name in ("block_a_extra.jsonl", "ai_block_a_extra.jsonl"):
            if (PROCESSED / "extra" / name).exists():
                records += read_jsonl(PROCESSED / "extra" / name)
    if run1 and (RUN1 / "ai_block_a_train.jsonl").exists():
        records += [r for r in read_jsonl(RUN1 / "ai_block_a_train.jsonl") if r["version"] == "topic"]
    if comments and (PROCESSED / "extra" / "comments_train.jsonl").exists():  # scripts/comment_pool.py
        records += [r for r in read_jsonl(PROCESSED / "extra" / "comments_train.jsonl")
                    if comments is True or r["provenance"] == "human" or r["meta"]["step"] == "comment_plain"]
    if human_cs and (PROCESSED / "extra" / "human_cs_rest.jsonl").exists():
        records += read_jsonl(PROCESSED / "extra" / "human_cs_rest.jsonl")
    if rednote and (EXTRA / "rednote_ai.jsonl").exists():
        ai = [r for r in read_jsonl(EXTRA / "rednote_ai.jsonl") if r["split"] == "train"]
        human = [r for r in read_jsonl(EXTRA / "rednote_human.jsonl") if r["split"] == "train"]
        if rednote == "balanced":
            rng = random.Random(0)
            human = [r for c in ("cs", "mono") for r in rng.sample(
                [h for h in human if h["condition"] == c],
                min(sum(a["condition"] == c for a in ai), sum(h["condition"] == c for h in human)))]
        records += ai + human
    if reviews and (EXTRA / "reviews_train.jsonl").exists():  # scripts/review_pool.py
        records += read_jsonl(EXTRA / "reviews_train.jsonl")
    return [r for r in records if r["condition"] in conditions]


class Surprisals(dict):
    """Per-token trigram surprisals by record id; computed with the frozen LM when missing."""

    def __init__(self):
        super().__init__({r["id"]: r["surprisals"] for r in read_jsonl(PROCESSED / "surprisal.jsonl")})
        if (RUN1 / "surprisal.jsonl").exists():
            for r in read_jsonl(RUN1 / "surprisal.jsonl"):
                self.setdefault(r["id"], r["surprisals"])
        self.lm = None

    def cover(self, records: list[dict]) -> None:
        missing = [r for r in records if r["id"] not in self]
        if missing:
            self.lm = self.lm or TrigramLM.load(REPO_ROOT / "models" / "trigram_kn.pkl")
            for r in missing:
                self[r["id"]] = [round(x, 4) for x in self.lm.surprisals(r["tokens"])]


def battery_sets(split: str = "dev") -> dict[str, list[dict]]:
    """The battery's texts: the dev halves, or (``split="test"``, the final run only) the test
    halves: Block A and B test, Q4's fold 1, LCCC's test replies, RedNote and DMSC test. ASCEND is
    a dev check only (all of its usable utterances were looked at during development)."""
    fold = 0 if split == "dev" else 1
    sets = {"dev": [r for r in block("block", "a", split) + block("ai_block", "a", split) if main_ai(r)],
            "q4_fold": fold}
    if (RUN1 / f"ai_block_a_{split}.jsonl").exists():
        sets["unseen"] = [r for r in read_jsonl(RUN1 / f"ai_block_a_{split}.jsonl")
                          if r["condition"] == "cs" and r["version"] == "topic"]
    attack = PROCESSED / "attack" / "ai_attack_main.jsonl"
    if attack.exists():
        sets["q4"] = [r for r in read_jsonl(attack) if r["fold"] == fold]
    sets["block_b"] = [r for r in block("block", "b", split) + block("ai_block", "b", split) if main_ai(r)]
    ascend = REPO_ROOT / "data" / "raw" / "ascend" / "ascend_transcripts.jsonl"
    if ascend.exists() and split == "dev":
        sets["ascend"] = ascend_records(ascend)
    comments = EXTRA / ("lccc_comments.jsonl" if split == "dev" else "lccc_comments_test.jsonl")
    if comments.exists():
        sets["comments"] = read_jsonl(comments)
    for key, name in (("humanize", "attack_humanize.jsonl"),            # scripts/humanize_attack.py:
                      ("humanize_gemma", "attack_humanize_gemma4.jsonl")):  # rewritten by DeepSeek, by Gemma
        if (EXTRA / name).exists():
            sets[key] = [r for r in read_jsonl(EXTRA / name) if r["fold"] == fold]
    for name, path in (("rednote_human", EXTRA / "rednote_human.jsonl"), ("rednote_ai", EXTRA / "rednote_ai.jsonl"),
                       ("dmsc", EXTRA / "dmsc_human.jsonl")):
        if path.exists():
            sets[name] = [r for r in read_jsonl(path) if r["split"] == split]
    return sets


def ascend_records(path: Path) -> list[dict]:
    """ASCEND utterances that code-switch by our level rule (normalized, 15+ characters)."""
    out = []
    for row in read_jsonl(path):
        text = normalize(row.get("transcription") or "")
        tokens = tokenize(text)
        if len(text) >= 15 and cs_level(tokens) >= 1:
            out.append({"id": f"ascend-{row['id']}", "text": text, "tokens": tokens, "pair": "zh-en",
                        "provenance": "human", "condition": "cs"})
    return out


# --------------------------------------------------------------------------- variants

class Maxent:
    """Our maxent detector (scripts/our_detector.py), on a choice of feature groups and training
    conditions; the L2 strength is chosen by AUROC on the code-switched dev posts, as there."""

    def __init__(self, groups=("G1", "G2", "G3"), conditions=("cs",), extra_features=None, extra=False, run1=False):
        self.groups, self.conditions, self.extra_features = tuple(groups), tuple(conditions), extra_features
        self.data = {"extra": extra, "run1": run1}

    def fit(self, surprisals: Surprisals, dev: list[dict]) -> dict:
        import our_detector as od
        from csdetect.detector.classifier import LogisticRegression

        train = training_records(self.conditions, **self.data)
        surprisals.cover(train + dev)
        featurizer = od.Featurizer(self.groups, surprisals)
        if self.extra_features:
            featurizer = self.extra_features(featurizer)
        self.featurizer = featurizer.fit(train)
        X = self.featurizer.transform(train)
        y = od.labels(train)
        dev_cs = [r for r in dev if r["condition"] == "cs"]
        Xd = self.featurizer.transform(dev_cs)
        best = None
        for l2 in od.L2_GRID:
            model = LogisticRegression(l2=l2, max_iter=500).fit(X, y)
            value = auroc(model.predict_proba(Xd).tolist(), [r["provenance"] for r in dev_cs])
            if best is None or value > best[0]:
                best = (value, l2, model)
        self.model = best[2]
        return {"train": len(train), "l2": best[1]}

    def score(self, records: list[dict], surprisals: Surprisals) -> list[float]:
        surprisals.cover(records)
        return self.model.predict_proba(self.featurizer.transform(records)).tolist()


class FineTuned:
    """A Chinese BERT-size classifier, fine-tuned on the Block A training posts."""

    def __init__(self, init: str, conditions=("cs", "mono"), epochs=3, lr=2e-5, max_len=160, batch=16, seed=0,
                 extra=False, run1=False, nopunct=False, augment=False, comments=False, human_cs=False,
                 rednote=False, freeze=0, reviews=False):
        self.init, self.conditions, self.nopunct, self.augment = init, tuple(conditions), nopunct, augment
        self.data = {"extra": extra, "run1": run1, "comments": comments, "human_cs": human_cs, "rednote": rednote,
                     "reviews": reviews}
        self.epochs, self.lr, self.max_len, self.batch, self.seed = epochs, lr, max_len, batch, seed
        self.freeze = freeze  # the embeddings and this many lower layers keep their released weights

    def text(self, r: dict) -> str:
        """The detector input, or with ``nopunct`` the same without punctuation, symbols and spacing."""
        x = detector_input(r)
        if self.nopunct:
            from csdetect.detector.features import strip_punctuation
            return strip_punctuation(x["text"], x["tokens"])[0]
        return x["text"]

    def fit(self, surprisals, dev) -> dict:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

        torch.manual_seed(self.seed)
        random.seed(self.seed)
        path = str(REPO_ROOT / "models" / "hf" / self.init)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=2).cuda()
        train = training_records(self.conditions, **self.data)
        if self.augment:  # AI training posts with words switched into English (scripts/augment_train.py)
            aug = PROCESSED / "extra" / "ai_train_swap.jsonl"
            train = train + [r for r in read_jsonl(aug) if r["condition"] in self.conditions]
        texts = [self.text(r) for r in train]
        labels = [1 if r["provenance"] == "ai" else 0 for r in train]
        order = list(range(len(train)))
        steps = self.epochs * ((len(order) + self.batch - 1) // self.batch)
        if self.freeze:
            base = self.model.base_model
            for p in [*base.embeddings.parameters(),
                      *(q for layer in base.encoder.layer[: self.freeze] for q in layer.parameters())]:
                p.requires_grad = False
        optim = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=self.lr,
                                  weight_decay=0.01)
        sched = get_linear_schedule_with_warmup(optim, int(0.06 * steps), steps)
        scaler = torch.amp.GradScaler("cuda")
        self.model.train()
        for _ in range(self.epochs):
            random.shuffle(order)
            for start in range(0, len(order), self.batch):
                idx = order[start:start + self.batch]
                enc = self.tok([texts[i] for i in idx], truncation=True, max_length=self.max_len, padding=True,
                               return_tensors="pt").to("cuda")
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = self.model(**enc, labels=torch.tensor([labels[i] for i in idx], device="cuda")).loss
                optim.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
                sched.step()
        self.model.eval()
        return {"train": len(train), "epochs": self.epochs, "lr": self.lr, **({"frozen_layers": self.freeze}
                                                                              if self.freeze else {})}

    def save(self, path: Path) -> None:
        self.model.save_pretrained(str(path))
        self.tok.save_pretrained(str(path))

    def load(self, path: Path) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(path)).cuda().eval()

    def score(self, records, surprisals) -> list[float]:
        import torch

        out = []
        with torch.no_grad():
            for start in range(0, len(records), 64):
                texts = [self.text(r) for r in records[start:start + 64]]
                enc = self.tok(texts, truncation=True, max_length=self.max_len, padding=True,
                               return_tensors="pt").to("cuda")
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = self.model(**enc).logits.float()
                out += torch.softmax(logits, dim=-1)[:, 1].tolist()
        return out


class Ensemble:
    """Saved fine-tuned variants (models/lab/<name>/, made with --save; a variant with epochs=0 is
    the released detector itself), combined by their log-odds, each standardized on the Block A
    dev posts so that a confident fine-tuned model does not drown out the others; the mean goes
    back through the logistic function, so every threshold rule still applies."""

    def __init__(self, members):
        self.members = tuple(members)

    def fit(self, surprisals, dev) -> dict:
        self.models, self.scale = [], []
        for name in self.members:
            member = VARIANTS[name]()
            if member.epochs == 0:
                member.fit(surprisals, dev)
            else:
                member.load(SAVED / name)
            self.models.append(member)
        dev = dev if dev is not None else battery_sets("dev")["dev"]
        for member in self.models:
            z = _logit(member.score(dev, surprisals))
            self.scale.append((float(z.mean()), float(z.std()) or 1.0))
        return {"members": list(self.members)}

    def score(self, records, surprisals) -> list[float]:
        z = np.mean([(_logit(m.score(records, surprisals)) - mu) / sd
                     for m, (mu, sd) in zip(self.models, self.scale)], axis=0)
        return (1 / (1 + np.exp(-z))).tolist()


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


AIGC = "yuchuantian/AIGC_detector_zhv3short"
VARIANTS = {
    "aigc_offtheshelf": lambda: FineTuned(AIGC, epochs=0),  # the released detector, not fine-tuned
    "maxent_cs": lambda: Maxent(conditions=("cs",)),
    "maxent_cs_mono": lambda: Maxent(conditions=("cs", "mono")),
    "maxent_g1_cs_mono": lambda: Maxent(groups=("G1",), conditions=("cs", "mono")),
    "bert_hc3_cs_mono": lambda: FineTuned("Hello-SimpleAI/chatgpt-detector-roberta-chinese"),
    "bert_aigc_cs_mono": lambda: FineTuned("yuchuantian/AIGC_detector_zhv3short"),
    "bert_aigc_multigen": lambda: FineTuned("yuchuantian/AIGC_detector_zhv3short", run1=True),
    "bert_aigc_extra": lambda: FineTuned("yuchuantian/AIGC_detector_zhv3short", extra=True),
    "bert_aigc_extra_multigen": lambda: FineTuned("yuchuantian/AIGC_detector_zhv3short", extra=True, run1=True),
    "bert_aigc_nopunct": lambda: FineTuned("yuchuantian/AIGC_detector_zhv3short", nopunct=True),
    "bert_aigc_augment": lambda: FineTuned("yuchuantian/AIGC_detector_zhv3short", augment=True),
    "bert_aigc_extra_augment": lambda: FineTuned("yuchuantian/AIGC_detector_zhv3short", extra=True, augment=True),
    "bert_aigc_extra_augment_comments": lambda: FineTuned("yuchuantian/AIGC_detector_zhv3short", extra=True,
                                                          augment=True, comments=True),
    "bert_aigc_extra_augment_comments_plain": lambda: FineTuned("yuchuantian/AIGC_detector_zhv3short", extra=True,
                                                                augment=True, comments="plain"),
    "bert_aigc_comments_balanced": lambda: FineTuned("yuchuantian/AIGC_detector_zhv3short", extra=True, augment=True,
                                                     comments=True, human_cs=True),
    "bert_aigc_all_balanced": lambda: FineTuned("yuchuantian/AIGC_detector_zhv3short", extra=True, augment=True,
                                                comments=True, run1=True, human_cs=True),
    "bert_aigc_all": lambda: FineTuned("yuchuantian/AIGC_detector_zhv3short", extra=True, augment=True,
                                       comments=True, run1=True),
    "bert_aigc_extra_augment_multigen": lambda: FineTuned("yuchuantian/AIGC_detector_zhv3short", extra=True,
                                                          augment=True, run1=True),
    "maxent_g1_extra": lambda: Maxent(groups=("G1",), conditions=("cs", "mono"), extra=True),
    "maxent_g1_multigen": lambda: Maxent(groups=("G1",), conditions=("cs", "mono"), run1=True),
    "bert_aigc_all_balanced_rednote": lambda: FineTuned(AIGC, extra=True, augment=True, comments=True, run1=True,
                                                        human_cs=True, rednote="balanced"),
    "bert_aigc_all_balanced_rednote_all": lambda: FineTuned(AIGC, extra=True, augment=True, comments=True,
                                                            run1=True, human_cs=True, rednote=True),
    # the embeddings and the lower six layers keep the released detector's weights (less forgetting?)
    "bert_aigc_all_balanced_rednote_freeze6": lambda: FineTuned(AIGC, extra=True, augment=True, comments=True,
                                                                run1=True, human_cs=True, rednote="balanced",
                                                                freeze=6),
    # and the review pool: Douban reviews by people and by DeepSeek (code-switching matched)
    "bert_aigc_all_balanced_rednote_reviews": lambda: FineTuned(AIGC, extra=True, augment=True, comments=True,
                                                                run1=True, human_cs=True, rednote="balanced",
                                                                reviews=True),
    "ensemble_balanced_pair": lambda: Ensemble(("bert_aigc_all_balanced", "bert_aigc_all_balanced_rednote")),
    # the strongest on Weibo beside the fairest (iteration 14)
    "ensemble_balanced_reviews": lambda: Ensemble(("bert_aigc_all_balanced", "bert_aigc_all_balanced_rednote_reviews")),
    "ensemble_balanced_rednote_all_reviews": lambda: Ensemble(("bert_aigc_all_balanced",
                                                               "bert_aigc_all_balanced_rednote_all",
                                                               "bert_aigc_all_balanced_rednote_reviews")),
    # the released detector beside a fine-tuned one: does it keep what fine-tuning forgets?
    "ensemble_offtheshelf_all_balanced": lambda: Ensemble(("aigc_offtheshelf", "bert_aigc_all_balanced")),
    "ensemble_offtheshelf_all_balanced_rednote": lambda: Ensemble(("aigc_offtheshelf",
                                                                   "bert_aigc_all_balanced_rednote")),
}


# --------------------------------------------------------------------------- battery

def r4(x):
    return None if x is None else round(float(x), 4)


def run_battery(model, surprisals: Surprisals, sets: dict, t: float | None = None) -> dict:
    """Every check on ``sets`` (battery_sets). The threshold flags 5% of the human Chinese-only
    posts of sets["dev"], unless ``t`` is given: the final run passes the dev threshold and
    runs the checks on the test halves."""
    dev = sets["dev"]
    s = dict(zip([r["id"] for r in dev], model.score(dev, surprisals)))
    h_cs = [s[r["id"]] for r in dev if r["provenance"] == "human" and r["condition"] == "cs"]
    h_mono = [s[r["id"]] for r in dev if r["provenance"] == "human" and r["condition"] == "mono"]
    a_cs = [s[r["id"]] for r in dev if r["provenance"] == "ai" and r["condition"] == "cs"]
    a_mono = [s[r["id"]] for r in dev if r["provenance"] == "ai" and r["condition"] == "mono"]
    if t is None:
        t = threshold_at_fpr(h_mono, FPR)
    out = {"auroc_cs": r4(auroc(a_cs + h_cs, ["ai"] * len(a_cs) + ["human"] * len(h_cs))),
           "auroc_mono": r4(auroc(a_mono + h_mono, ["ai"] * len(a_mono) + ["human"] * len(h_mono))),
           "fpr_cs_at_mono": r4(np.mean(np.array(h_cs) >= t)),
           "fpr_mono_at_mono": r4(np.mean(np.array(h_mono) >= t)),
           "recall_cs_at_mono": r4(np.mean(np.array(a_cs) >= t)),
           "recall_mono_at_mono": r4(np.mean(np.array(a_mono) >= t))}
    if "unseen" in sets:
        u = sets["unseen"]
        su = model.score(u, surprisals)
        out["unseen"] = {}
        for g in sorted({r["meta"]["model"] for r in u}):
            vals = [x for r, x in zip(u, su) if r["meta"]["model"] == g]
            out["unseen"][g] = r4(auroc(vals + h_cs, ["ai"] * len(vals) + ["human"] * len(h_cs)))
    if "q4" in sets:
        q = sets["q4"]
        sq = model.score(q, surprisals)
        rates = {}
        for who, keep in (("all", lambda r: True), ("deepseek", lambda r: r["generator"] == "deepseek-flash")):
            rates[who] = {c: r4(np.mean([x >= t for r, x in zip(q, sq) if keep(r) and r["attack_condition"] == c]))
                          for c in ("plain", "cs", "syn", "swap")}
            rates[who]["gap_prompt"] = r4(rates[who]["plain"] - rates[who]["cs"])
            rates[who]["gap_edit"] = r4(rates[who]["syn"] - rates[who]["swap"])
        out[f"q4_fold{sets.get('q4_fold', 0)}"] = rates
    if sets.get("block_b"):
        b = sets["block_b"]
        sb = dict(zip([r["id"] for r in b], model.score(b, surprisals)))
        prov = [r["provenance"] for r in b]
        out["block_b_auroc"] = r4(auroc([sb[r["id"]] for r in b], prov))
        groups: dict = {}
        for r in b:
            groups.setdefault(r["group_id"], {})[r["version"]] = sb[r["id"]]
        human = [g["original"] - g["translation"] for g in groups.values() if "original" in g and "translation" in g]
        ai = [g["topic"] - g["mono_rewrite"] for g in groups.values() if "topic" in g and "mono_rewrite" in g]
        out["block_b_shift_human"], out["block_b_shift_ai"] = r4(np.median(human)), r4(np.median(ai))
    if sets.get("ascend"):
        sa = model.score(sets["ascend"], surprisals)
        out["ascend_fpr"] = r4(np.mean(np.array(sa) >= t))
        out["ascend_n"] = len(sa)
    if sets.get("comments"):  # human Weibo replies (LCCC): comments against comments
        sc = model.score(sets["comments"], surprisals)
        out["comments_fpr"] = r4(np.mean(np.array(sc) >= t))
        if "q4" in sets:
            for c in ("plain", "cs"):
                vals = [x for r, x in zip(sets["q4"], sq) if r["attack_condition"] == c]
                out[f"comments_auroc_{c}"] = r4(auroc(vals + sc, ["ai"] * len(vals) + ["human"] * len(sc)))
            # Gemma 4 E4B is in no training set of any variant: the one generator unseen by all of them.
            for c in ("plain", "cs"):
                vals = [x for r, x in zip(sets["q4"], sq) if r["attack_condition"] == c and r["generator"] == "gemma-4-e4b"]
                out[f"gemma_comments_auroc_{c}"] = r4(auroc(vals + sc, ["ai"] * len(vals) + ["human"] * len(sc)))
    for key in ("humanize", "humanize_gemma"):  # each plain comment against its "real person" rewrite
        if not (sets.get(key) and "q4" in sets):
            continue
        hz = sets[key]
        sh = model.score(hz, surprisals)
        plain = {r["id"]: x for r, x in zip(sets["q4"], sq) if r["attack_condition"] == "plain"}
        res = {}
        for who, keep in (("all", lambda r: True), ("deepseek", lambda r: r["generator"] == "deepseek-flash")):
            pairs = [(plain[r["meta"]["plain_id"]], x) for r, x in zip(hz, sh)
                     if keep(r) and r["meta"]["plain_id"] in plain]
            res[who] = {"pairs": len(pairs), "plain": r4(np.mean([p >= t for p, _ in pairs])),
                        "humanized": r4(np.mean([x >= t for _, x in pairs]))}
            res[who]["gap"] = r4(res[who]["plain"] - res[who]["humanized"])
        if sets.get("comments"):
            res["auroc_vs_human_comments"] = r4(auroc(sh + sc, ["ai"] * len(sh) + ["human"] * len(sc)))
        out[key] = res
    if sets.get("rednote_human") and sets.get("rednote_ai"):
        out.update(rednote_checks(model, surprisals, sets["rednote_human"], sets["rednote_ai"], t))
    if sets.get("dmsc"):  # human movie reviews: no AI side, so false positives only
        d = sets["dmsc"]
        sd = model.score(d, surprisals)
        for c in ("cs", "mono"):
            out[f"dmsc_fpr_{c}"] = r4(np.mean([x >= t for r, x in zip(d, sd) if r["condition"] == c]))
    return out


def rednote_checks(model, surprisals, human: list[dict], ai: list[dict], t: float) -> dict:
    """Xiaohongshu notes, human (2020-2022) and by 17 LLMs: does the detector carry over to a new
    platform and to generators it never saw?"""
    sh, sa = model.score(human, surprisals), model.score(ai, surprisals)

    def against_human(vals, pool=sh):
        return r4(auroc(vals + pool, ["ai"] * len(vals) + ["human"] * len(pool))) if vals else None

    held = [r["meta"]["model_family"] in HELD_OUT_FAMILIES for r in ai]
    h_cs = [x for r, x in zip(human, sh) if r["condition"] == "cs"]
    out = {"rednote_fpr": r4(np.mean(np.array(sh) >= t)),
           "rednote_fpr_cs": r4(np.mean(np.array(h_cs) >= t)),
           "rednote_recall": r4(np.mean(np.array(sa) >= t)),
           "rednote_auroc": against_human(sa),
           "rednote_auroc_cs": against_human([x for r, x in zip(ai, sa) if r["condition"] == "cs"], h_cs),
           "rednote_auroc_seen_families": against_human([x for x, h in zip(sa, held) if not h]),
           "rednote_auroc_held_out_families": against_human([x for x, h in zip(sa, held) if h]),
           # with a threshold set on the platform's own human chunks (5% of them flagged)
           "rednote_recall_own_threshold": r4(np.mean(np.array(sa) >= threshold_at_fpr(sh, FPR)))}
    out["rednote_by_model"] = {}
    for m in sorted({r["meta"]["model"] for r in ai}):
        vals = [x for r, x in zip(ai, sa) if r["meta"]["model"] == m]
        out["rednote_by_model"][m] = {"auroc": against_human(vals), "recall": r4(np.mean(np.array(vals) >= t))}
    return out


TABLE_MARK = "## Results table (written by scripts/detector_lab.py from results/tables/lab/)"


def write_log() -> None:
    """Rewrite the results table of docs/detector_iterations.md from every variant's JSON file;
    the text above the table is kept."""
    text = LOG.read_text(encoding="utf-8") if LOG.exists() else "# Detector iterations (run 2, dev only)\n"
    head = text.split("## Results table")[0].rstrip() + "\n\n"
    rows = [TABLE_MARK, "",
            "| variant | trained on | AUROC cs / mono | FPR human cs @ mono thr. | recall cs | unseen gens | "
            "Q4 flags plain / cs / swap | Block B AUROC; AI shift | ASCEND FPR | human comments: FPR; AUROC plain / cs | "
            "RedNote: FPR; AUROC seen / held-out families | DMSC FPR cs / mono | humanized comments: flags plain / "
            "rewritten |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda x, d=2: "–" if x is None else f"{x:.{d}f}"  # noqa: E731
    for path in sorted(LAB.glob("*.json"), key=lambda p: p.stat().st_mtime):
        res = json.loads(path.read_text(encoding="utf-8"))
        q = (res.get("q4_fold0") or {}).get("all", {})
        hz = (res.get("humanize") or {}).get("all", {})
        unseen = ", ".join(f"{k.split('-')[0]} {v:.2f}" for k, v in (res.get("unseen") or {}).items())
        fit = res.get("fit", {})
        trained = ("not fine-tuned" if fit.get("epochs") == 0 else f"{fit['train']} texts" if fit.get("train") is not None
                   else "mean of " + " + ".join(fit.get("members", [])))
        rows.append(f"| {path.stem} | {trained} | {fmt(res['auroc_cs'], 3)} / "
                    f"{fmt(res['auroc_mono'], 3)} | {fmt(res['fpr_cs_at_mono'], 3)} | {fmt(res['recall_cs_at_mono'], 3)} | "
                    f"{unseen} | {fmt(q.get('plain'))} / {fmt(q.get('cs'))} / {fmt(q.get('swap'))} | "
                    f"{fmt(res.get('block_b_auroc'))}; {fmt(res.get('block_b_shift_ai'), 3)} | {fmt(res.get('ascend_fpr'), 3)} | "
                    f"{fmt(res.get('comments_fpr'), 3)}; {fmt(res.get('comments_auroc_plain'), 3)} / "
                    f"{fmt(res.get('comments_auroc_cs'), 3)} | {fmt(res.get('rednote_fpr'), 3)}; "
                    f"{fmt(res.get('rednote_auroc_seen_families'), 3)} / "
                    f"{fmt(res.get('rednote_auroc_held_out_families'), 3)} | "
                    f"{fmt(res.get('dmsc_fpr_cs'), 3)} / {fmt(res.get('dmsc_fpr_mono'), 3)} | "
                    f"{fmt(hz.get('plain'))} / {fmt(hz.get('humanized'))} |")
    LOG.write_text(head + "\n".join(rows) + "\n", encoding="utf-8")


FPR_KEYS = ("fpr_cs_at_mono", "comments_fpr", "rednote_fpr", "dmsc_fpr_cs", "dmsc_fpr_mono")


def robustness(res: dict) -> float | None:
    """The mean of the four robustness numbers of the freeze rule (docs/detector_iterations.md)."""
    q = (res.get("q4_fold0") or {}).get("all", {})
    parts = [res.get("rednote_auroc_held_out_families"),
             None if res.get("gemma_comments_auroc_plain") is None
             else (res["gemma_comments_auroc_plain"] + res["gemma_comments_auroc_cs"]) / 2,
             min(q[c] for c in ("plain", "cs", "syn", "swap")) if q else None,
             _humanized(res)]
    return None if None in parts else sum(parts) / 4


def _humanized(res: dict) -> float | None:
    """The flag rate of the rewritten fold-0 comments: the mean over the rewriters there are
    results for (DeepSeek's rewrites, and Gemma's once they exist)."""
    rates = [(res.get(k) or {}).get("all", {}).get("humanized") for k in ("humanize", "humanize_gemma")]
    rates = [x for x in rates if x is not None]
    return sum(rates) / len(rates) if rates else None


def choose(results: dict[str, dict]) -> tuple[int, list[tuple[str, float, float]]]:
    """The freeze rule: variants with AUROC >= 0.98 on both kinds of dev posts and every human
    false-positive rate within the bound (6%, raised a point at a time until one variant meets
    it), ranked by robustness. Returns the bound in percent and (variant, robustness, highest FPR)."""
    eligible = {n: r for n, r in results.items() if r["auroc_cs"] >= 0.98 and r["auroc_mono"] >= 0.98
                and None not in [r.get(k) for k in FPR_KEYS] and robustness(r) is not None}
    for bound in range(6, 101):
        ranked = sorted(((n, robustness(r), max(r[k] for k in FPR_KEYS)) for n, r in eligible.items()
                         if max(r[k] for k in FPR_KEYS) <= bound / 100), key=lambda x: -x[1])
        if ranked or not eligible:
            return bound, ranked
    return 100, []


SCORES = REPO_ROOT / "results" / "scores"
FINAL = REPO_ROOT / "results" / "tables" / "test_lab.json"


def frozen(name: str):
    """A saved variant, loaded from models/lab/ (an ensemble loads its members)."""
    model = VARIANTS[name]()
    if isinstance(model, Ensemble) or model.epochs == 0:  # the released detector needs no saved copy
        model.fit(None, None)
    else:
        model.load(SAVED / name)
    return model


def write_scores(model, name: str, splits, surprisals) -> Path:
    """Scores of every Block A and B record of the splits (all generators and versions), as a score
    file that scripts/evaluate.py reads like the other detectors': results/scores/lab_<name>.jsonl."""
    records = [r for split in splits for prefix in ("block", "ai_block") for b in ("a", "b")
               for r in block(prefix, b, split)]
    path = SCORES / f"lab_{name}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r, x in zip(records, model.score(records, surprisals)):
            f.write(json.dumps({"id": r["id"], "score": round(float(x), 6)}) + "\n")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", nargs="*", default=[])
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--seeds", nargs="*", type=int, default=[],
                        help="fine-tuned variants: one run per seed, saved as <variant>_s<seed>")
    parser.add_argument("--save", action="store_true", help="fine-tuned variants: keep the model in models/lab/")
    parser.add_argument("--rescore", action="store_true",
                        help="score saved fine-tuned variants on the current battery, without training")
    parser.add_argument("--scores", action="store_true",
                        help="one saved variant: write its scores of the dev records to results/scores/")
    parser.add_argument("--final", action="store_true",
                        help="the final run only (scripts/final_run.py): the frozen variant's checks on the test "
                             "halves, with the dev threshold, and its dev and test scores")
    parser.add_argument("--choose", action="store_true",
                        help="apply the freeze rule of docs/detector_iterations.md to every result in results/tables/lab/")
    args = parser.parse_args(argv)
    if args.choose:
        results = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(LAB.glob("*.json"))}
        bound, ranked = choose(results)
        print(f"FPR bound {bound}%; {len(ranked)} variants meet it, by robustness:")
        for name, value, worst in ranked:
            print(f"  {name:45s} robustness {value:.4f}   highest human FPR {worst:.3f}")
        return 0
    if args.list or not args.variant:
        print("\n".join(VARIANTS))
        return 0
    if args.final or args.scores:
        if len(args.variant) != 1:
            raise SystemExit("--final and --scores take one variant: the frozen detector")
        if args.final and FINAL.exists():
            raise SystemExit(f"{FINAL} exists: the test battery runs once")
        name, surprisals = args.variant[0], Surprisals()
        model = frozen(name)
        if args.final:
            dev = battery_sets("dev")["dev"]
            h_mono = [r for r in dev if r["provenance"] == "human" and r["condition"] == "mono"]
            t = threshold_at_fpr(model.score(h_mono, surprisals), FPR)
            res = run_battery(model, surprisals, battery_sets("test"), t=t)
            res.update(variant=name, threshold=r4(t), threshold_from="5% of the dev human Chinese-only posts")
            FINAL.write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(json.dumps(res), flush=True)
        print("scores ->", write_scores(model, name, ("dev", "test") if args.final else ("dev",), surprisals))
        return 0
    sets = battery_sets()
    surprisals = Surprisals()
    LAB.mkdir(parents=True, exist_ok=True)
    jobs = []  # (saved name, variant, seed); models are built one at a time
    for name in args.variant:
        if args.seeds and isinstance(VARIANTS[name](), FineTuned):
            jobs += [(f"{name}_s{seed}", name, seed) for seed in args.seeds]
        else:
            jobs.append((name, name, None))
    for saved, name, seed in jobs:
        model = VARIANTS[name]()
        if seed is not None:
            model.seed = seed
        started = dt.datetime.now()
        if args.rescore and (SAVED / saved).exists():
            old = json.loads((LAB / f"{saved}.json").read_text(encoding="utf-8"))
            model.load(SAVED / saved)
            info, seconds = old["fit"], old["seconds"]
        else:
            info = model.fit(surprisals, sets["dev"])
            seconds = round((dt.datetime.now() - started).total_seconds(), 1)
            if args.save and isinstance(model, FineTuned) and model.epochs > 0:
                model.save(SAVED / saved)
        res = run_battery(model, surprisals, sets)
        res["fit"], res["seconds"] = info, seconds
        (LAB / f"{saved}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        write_log()
        print(saved, json.dumps(res), flush=True)
        gpu = [m for m in getattr(model, "models", [model]) if isinstance(m, FineTuned)]
        if gpu:  # free the GPU before the next model
            import torch

            for m in gpu:
                del m.model
            torch.cuda.empty_cache()
        del model
    return 0


if __name__ == "__main__":
    sys.exit(main())
