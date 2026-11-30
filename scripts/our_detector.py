"""Train and evaluate our detector, its ablation, the baselines and the probes (HANDOVER.md, step 8).

    python scripts/our_detector.py             # train on Block A train, tune and report on dev
    python scripts/our_detector.py --final     # also score the test split with the frozen settings

Training data: the code-switched human originals and the AI topic texts
(main generators) of the Block A train split. Features come from the text
alone, through csdetect.schema.detector_input.

Configurations (docs/research_plan.md, section 8):

    G1, G1+G2, G1+G2+G3, G3           the ablation
    G1-nopunct, G1+G2+G3-nopunct      robustness: the same without punctuation, symbols
                                      and spacing (features.strip_punctuation), so that
                                      only the words are left
    majority, perplexity              the baselines to beat
    probe_length, probe_format, probe_english_share
                                      shortcut probes: an AUROC above 0.6 on dev is an alarm

The L2 strength of each configuration is chosen by AUROC on the
code-switched dev posts and then frozen. Scores for every Block A and B
record of the scored splits go to results/scores/maxent_<config>.jsonl;
the tables go to results/tables/our_detector_<split>.json. Harder test:
cross-source (train on Weibo, evaluate on Reddit, and the reverse); the
held-out generator is evaluated in scripts/evaluate.py on the test split.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from csdetect.codeswitch import script_tags  # noqa: E402
from csdetect.detector.classifier import LogisticRegression, Standardizer  # noqa: E402
from csdetect.detector.features import (  # noqa: E402
    NgramVectorizer, codeswitch_features, lm_features, probe_features, strip_punctuation,
)
from csdetect.evaluation.metrics import auroc  # noqa: E402
from csdetect.io import read_jsonl, write_jsonl  # noqa: E402
from csdetect.lm.trigram import EOS, TrigramLM  # noqa: E402
from csdetect.schema import detector_input  # noqa: E402

PROCESSED = REPO_ROOT / "data" / "processed"
SCORES = REPO_ROOT / "results" / "scores"
TABLES = REPO_ROOT / "results" / "tables"
CONFIGS = {
    "G1": ("G1",), "G1+G2": ("G1", "G2"), "G1+G2+G3": ("G1", "G2", "G3"), "G3": ("G3",),
    "G1-nopunct": ("G1", "nopunct"), "G1+G2+G3-nopunct": ("G1", "G2", "G3", "nopunct"),
    "probe_length": ("length",), "probe_format": ("format",), "probe_english_share": ("english_share",),
}
L2_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
HELD_OUT = json.loads((REPO_ROOT / "configs" / "generation.json").read_text(encoding="utf-8"))["held_out"]


def load(split):
    records = []
    for prefix in ("block", "ai_block"):
        for block in ("a", "b"):
            path = PROCESSED / f"{prefix}_{block}_{split}.jsonl"
            if path.exists():
                records += read_jsonl(path)
    return records


def training_set(records):
    """Code-switched human originals and main-generator AI topic texts of Block A."""
    return [r for r in records if r["block"] == "A" and r["condition"] == "cs"
            and (r["version"] == "original" or (r["version"] == "topic" and r["meta"]["model"] != HELD_OUT))]


class Featurizer:
    """Feature matrices for one configuration, fitted on the training texts."""

    def __init__(self, groups, surprisals):
        self.groups = set(groups)
        self.surprisals = surprisals

    def _inputs(self, records):
        """(detector input, surprisals) per record; without punctuation for the -nopunct configurations."""
        out = []
        for r in records:
            x, s = detector_input(r), self.surprisals.get(r["id"])
            if "nopunct" in self.groups:
                text, tokens, s = strip_punctuation(x["text"], x["tokens"], s)
                x = {**x, "text": text, "tokens": tokens}
            out.append((x, s))
        return out

    def _dense(self, inputs):
        rows = []
        for x, s in inputs:
            tokens = x["tokens"]
            tags = script_tags(tokens)
            row = {}
            if "G2" in self.groups:
                row.update(lm_features(s))
            if "G3" in self.groups:
                row.update(codeswitch_features(tokens, tags, s))
            for probe in ("length", "format", "english_share"):
                if probe in self.groups:
                    row.update(probe_features(x["text"], tokens, tags, probe))
            rows.append(row)
        return rows

    def fit(self, records):
        inputs = self._inputs(records)
        if "G1" in self.groups:
            self.vectorizer = NgramVectorizer(min_df=2, max_features=50_000).fit(
                [x["text"] for x, _ in inputs], [x["tokens"] for x, _ in inputs])
        dense = self._dense(inputs)
        self.columns = sorted({k for row in dense for k in row})
        if self.columns:
            self.scaler = Standardizer().fit(np.array([[row.get(c, 0.0) for c in self.columns] for row in dense]))
        return self

    def transform(self, records):
        inputs = self._inputs(records)
        parts = []
        if "G1" in self.groups:
            parts.append(self.vectorizer.transform([x["text"] for x, _ in inputs], [x["tokens"] for x, _ in inputs]))
        if self.columns:
            dense = self._dense(inputs)
            matrix = self.scaler.transform(np.array([[row.get(c, 0.0) for c in self.columns] for row in dense]))
            parts.append(sparse.csr_matrix(matrix))
        return sparse.hstack(parts).tocsr() if len(parts) > 1 else parts[0]


def labels(records):
    return [1 if r["provenance"] == "ai" else 0 for r in records]


def top_ngrams(featurizer, model, k=30):
    """The n-grams with the largest weights towards AI and towards human (G1 comes first in X)."""
    vocabulary = featurizer.vectorizer.vocabulary_
    names = sorted(vocabulary, key=vocabulary.get)
    weights = model.coef_[: len(names)]
    order = np.argsort(weights)
    return {"ai": [[names[i], round(float(weights[i]), 3)] for i in order[::-1][:k]],
            "human": [[names[i], round(float(weights[i]), 3)] for i in order[:k]]}


def fit_config(name, train, dev_cs, surprisals):
    """Choose L2 by AUROC on the code-switched dev posts; return (featurizer, model, table)."""
    featurizer = Featurizer(CONFIGS[name], surprisals).fit(train)
    X_train, X_dev = featurizer.transform(train), featurizer.transform(dev_cs)
    table, best = {}, None
    for l2 in L2_GRID:
        model = LogisticRegression(l2=l2, max_iter=500).fit(X_train, labels(train))
        value = auroc(model.predict_proba(X_dev).tolist(), [r["provenance"] for r in dev_cs])
        table[str(l2)] = round(value, 4)
        if best is None or value > best[0]:
            best = (value, l2, model)
    return featurizer, best[2], {"dev_auroc_by_l2": table, "l2": best[1], "dev_auroc_cs": round(best[0], 4)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args(argv)
    surprisals = {r["id"]: r["surprisals"] for r in read_jsonl(PROCESSED / "surprisal.jsonl")}
    train_all, dev_all = load("train"), load("dev")
    train = training_set(train_all)
    dev_cs = training_set(dev_all)
    dev_mono = [r for r in dev_all if r["block"] == "A" and r["condition"] == "mono"
                and (r["version"] == "original" or r["meta"]["model"] != HELD_OUT)]
    print(f"train {len(train)} ({sum(labels(train))} AI); dev cs {len(dev_cs)}, dev mono {len(dev_mono)}", flush=True)
    splits_to_score = ["dev"] + (["test"] if args.final else [])
    scored = {s: (dev_all if s == "dev" else load("test")) for s in splits_to_score}
    results, ngrams = {}, {}

    for name in CONFIGS:
        featurizer, model, table = fit_config(name, train, dev_cs, surprisals)
        table["dev_auroc_mono"] = round(auroc(model.predict_proba(featurizer.transform(dev_mono)).tolist(),
                                              [r["provenance"] for r in dev_mono]), 4)
        results[name] = table
        if name in ("G1", "G1-nopunct"):
            ngrams[name] = top_ngrams(featurizer, model)
        if name == "G3":  # standardized features, so the weights are comparable
            ngrams[name] = dict(sorted(((c, round(float(w), 3)) for c, w in zip(featurizer.columns, model.coef_)),
                                       key=lambda kv: -abs(kv[1])))
        print(f"  {name:<20} l2={table['l2']:<8} dev AUROC cs {table['dev_auroc_cs']:.3f}  mono {table['dev_auroc_mono']:.3f}",
              flush=True)
        if not name.startswith("probe"):
            for split, records in scored.items():
                values = model.predict_proba(featurizer.transform(records)).tolist()
                path = SCORES / f"maxent_{name.replace('+', '_')}.jsonl"
                existing = {r["id"]: r["score"] for r in read_jsonl(path)} if path.exists() else {}
                existing.update({r["id"]: v for r, v in zip(records, values)})
                write_jsonl([{"id": i, "score": s} for i, s in sorted(existing.items())], path)

    # Baselines: majority class (AUROC 0.5 by definition) and perplexity alone.
    lm = TrigramLM.load(REPO_ROOT / "models" / "trigram_kn.pkl")
    ppl = {r["id"]: -2 ** (sum(lm.surprisals(list(r["tokens"]) + [EOS])) / (len(r["tokens"]) + 1))
           for s in scored.values() for r in s}
    results["perplexity"] = {"dev_auroc_cs": round(auroc([ppl[r["id"]] for r in dev_cs], [r["provenance"] for r in dev_cs]), 4),
                             "dev_auroc_mono": round(auroc([ppl[r["id"]] for r in dev_mono], [r["provenance"] for r in dev_mono]), 4)}
    results["majority"] = {"dev_auroc_cs": 0.5, "dev_auroc_mono": 0.5,
                           "label": "ai" if sum(labels(train)) >= len(train) / 2 else "human"}
    write_jsonl([{"id": i, "score": s} for i, s in sorted(ppl.items())], SCORES / "perplexity_trigram.jsonl")
    print(f"  perplexity baseline: dev AUROC cs {results['perplexity']['dev_auroc_cs']:.3f}", flush=True)

    # Cross-source: train on one source, evaluate on the other (dev).
    cross = {}
    for src_train, src_test in (("weibo_senti_100k", "reddit_china_irl"), ("reddit_china_irl", "weibo_senti_100k")):
        tr = [r for r in train if r["source"] == src_train]
        te = [r for r in dev_cs if r["source"] == src_test]
        l2 = results["G1+G2+G3"]["l2"]
        featurizer = Featurizer(CONFIGS["G1+G2+G3"], surprisals).fit(tr)
        model = LogisticRegression(l2=l2).fit(featurizer.transform(tr), labels(tr))
        cross[f"{src_train}->{src_test}"] = round(auroc(model.predict_proba(featurizer.transform(te)).tolist(),
                                                        [r["provenance"] for r in te]), 4)
    results["cross_source_G1+G2+G3"] = cross
    print("  cross-source:", cross, flush=True)

    # Cross-generator: train with one main generator's AI texts, evaluate on each one's (dev).
    # Each generator wrote for half of the groups, so the AI test texts are never the training ones.
    generators = sorted({r["meta"]["model"] for r in train if r["provenance"] == "ai"})
    if len(generators) > 1:
        l2 = results["G1+G2+G3"]["l2"]
        matrix = {}
        for g_train in generators:
            tr = [r for r in train if r["provenance"] == "human" or r["meta"]["model"] == g_train]
            featurizer = Featurizer(CONFIGS["G1+G2+G3"], surprisals).fit(tr)
            model = LogisticRegression(l2=l2).fit(featurizer.transform(tr), labels(tr))
            for g_test in generators:
                te = [r for r in dev_cs if r["provenance"] == "human" or r["meta"]["model"] == g_test]
                matrix[f"{g_train}->{g_test}"] = round(auroc(model.predict_proba(featurizer.transform(te)).tolist(),
                                                             [r["provenance"] for r in te]), 4)
        results["cross_generator_G1+G2+G3"] = matrix
        print("  cross-generator:", matrix, flush=True)

    # Generators never seen in training: since run 2 the detector learns from DeepSeek only, so
    # test it on the local models' texts of run 1 (data/archive/run1_local/), dev split.
    run1 = REPO_ROOT / "data" / "archive" / "run1_local" / "processed"
    if (run1 / "ai_block_a_dev.jsonl").exists():
        old_ai = [r for r in read_jsonl(run1 / "ai_block_a_dev.jsonl") if r["condition"] == "cs" and r["version"] == "topic"]
        surprisals.update({r["id"]: r["surprisals"] for r in read_jsonl(run1 / "surprisal.jsonl") if r["id"].count(".")})
        human_dev = [r for r in dev_cs if r["provenance"] == "human"]
        unseen = {}
        for name in ("G1", "G1+G2+G3"):
            featurizer = Featurizer(CONFIGS[name], surprisals).fit(train)
            model = LogisticRegression(l2=results[name]["l2"], max_iter=500).fit(featurizer.transform(train), labels(train))
            for g in sorted({r["meta"]["model"] for r in old_ai}):
                te = human_dev + [r for r in old_ai if r["meta"]["model"] == g]
                unseen[f"{name}->{g}"] = round(auroc(model.predict_proba(featurizer.transform(te)).tolist(),
                                                     [r["provenance"] for r in te]), 4)
        results["unseen_generators_run1_dev"] = unseen
        print("  unseen generators (run 1, dev):", unseen, flush=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "our_detector_dev.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    # Single n-grams only (each seen in at least two training texts), so no post text is kept.
    (TABLES / "our_detector_ngrams.json").write_text(json.dumps(ngrams, indent=1, ensure_ascii=False),
                                                     encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
