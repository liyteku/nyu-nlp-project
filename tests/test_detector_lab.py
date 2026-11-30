"""Tests for the RedNote and DMSC parts of scripts/detector_lab.py, with a stand-in model."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import detector_lab as lab  # noqa: E402


class Oracle:
    """Scores AI texts 0.9 and human texts 0.1, except texts marked 'hard', which score 0.5."""

    def score(self, records, surprisals):
        return [0.5 if "hard" in r["text"] else 0.9 if r["provenance"] == "ai" else 0.1 for r in records]


def _chunk(i, provenance, condition="mono", model=None, family=None, split="dev", text="文本"):
    r = {"id": f"{provenance}{i}", "text": text, "provenance": provenance, "condition": condition, "split": split}
    if provenance == "ai":
        r["meta"] = {"model": model, "model_family": family}
    return r


def test_rednote_checks_by_family_and_model():
    human = [_chunk(i, "human", "cs" if i % 2 else "mono") for i in range(10)] + [_chunk(99, "human", text="hard")]
    ai = ([_chunk(i, "ai", model="gpt-4o", family="gpt") for i in range(5)]
          + [_chunk(10 + i, "ai", model="claude-sonnet-4", family="anthropic", text="hard") for i in range(5)])
    out = lab.rednote_checks(Oracle(), None, human, ai, t=0.6)
    assert out["rednote_fpr"] == 0.0 and out["rednote_auroc_seen_families"] == 1.0
    # Claude's chunks tie with one human chunk and sit above the other ten.
    assert 0.9 < out["rednote_auroc_held_out_families"] < 1.0
    assert set(out["rednote_by_model"]) == {"gpt-4o", "claude-sonnet-4"}
    assert out["rednote_by_model"]["claude-sonnet-4"]["recall"] == 0.0
    assert out["rednote_recall"] == 0.5


def test_run_battery_uses_a_given_threshold_and_names_the_fold():
    dev = ([_chunk(i, "human", "mono") for i in range(20)] + [_chunk(20 + i, "human", "cs") for i in range(20)]
           + [_chunk(40 + i, "ai", "mono", "deepseek-flash", "deepseek") for i in range(5)]
           + [_chunk(50 + i, "ai", "cs", "deepseek-flash", "deepseek") for i in range(5)])
    q4 = [dict(_chunk(60 + i, "ai", "cs", "deepseek-flash", "deepseek"), attack_condition=c, generator="deepseek-flash")
          for i, c in enumerate(("plain", "cs", "syn", "swap"))]
    sets = {"dev": dev, "q4": q4, "q4_fold": 1}
    out = lab.run_battery(Oracle(), None, sets, t=0.95)  # above every score: nothing is flagged
    assert out["fpr_mono_at_mono"] == 0.0 and out["recall_cs_at_mono"] == 0.0
    assert "q4_fold1" in out and out["q4_fold1"]["all"]["plain"] == 0.0
    out = lab.run_battery(Oracle(), None, sets)  # threshold from the human Chinese-only posts
    assert out["recall_cs_at_mono"] == 1.0 and out["auroc_cs"] == 1.0


def test_ensemble_standardizes_log_odds_before_averaging():
    class Fixed:
        epochs = 1

        def __init__(self, scores):
            self.scores = scores

        def score(self, records, surprisals):
            return [self.scores[r["id"]] for r in records]

    recs = [{"id": i} for i in range(4)]
    confident = Fixed({0: 1e-6, 1: 1e-5, 2: 1 - 1e-5, 3: 1 - 1e-6})   # log-odds of about +-12
    shy = Fixed({0: 0.45, 1: 0.55, 2: 0.40, 3: 0.60})               # log-odds of about +-0.4
    ens = lab.Ensemble(("a", "b"))
    ens.models = [confident, shy]
    ens.scale = []
    for m in ens.models:
        z = lab._logit(m.score(recs, None))
        ens.scale.append((float(z.mean()), float(z.std())))
    out = ens.score(recs, None)
    # Standardized, the shy model counts as much as the confident one: it reorders texts 2 and 1.
    assert out[2] < out[3] and abs(out[1] - out[2]) < 0.2


def _result(auroc=0.99, fpr=0.05, held=0.8, gemma=0.9, q4=0.85, human=0.7):
    return {"auroc_cs": auroc, "auroc_mono": auroc, "fpr_cs_at_mono": fpr, "comments_fpr": 0.04, "rednote_fpr": 0.03,
            "dmsc_fpr_cs": 0.04, "dmsc_fpr_mono": 0.04, "rednote_auroc_held_out_families": held,
            "gemma_comments_auroc_plain": gemma, "gemma_comments_auroc_cs": gemma,
            "q4_fold0": {"all": {"plain": q4, "cs": q4 + 0.05, "syn": q4, "swap": q4 + 0.02}},
            "humanize": {"all": {"humanized": human}}}


def test_choose_applies_the_freeze_rule():
    results = {"good": _result(), "robust_but_unfair": _result(fpr=0.08, held=0.95),
               "weak_on_dev": _result(auroc=0.97, held=0.99), "better": _result(human=0.8)}
    bound, ranked = lab.choose(results)
    assert bound == 6 and [n for n, _, _ in ranked] == ["better", "good"]
    assert abs(ranked[1][1] - (0.8 + 0.9 + 0.85 + 0.7) / 4) < 1e-9
    bound, ranked = lab.choose({"unfair": _result(fpr=0.081), "less_unfair": _result(fpr=0.075, held=0.5)})
    assert bound == 8 and [n for n, _, _ in ranked] == ["less_unfair"]


def test_training_records_balances_rednote_by_condition(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "block", lambda prefix, name, split: [])
    monkeypatch.setattr(lab, "EXTRA", tmp_path)
    ai = [_chunk(i, "ai", "cs" if i < 2 else "mono", "gpt-4o", "gpt", "train") for i in range(6)]
    ai.append(_chunk(50, "ai", "mono", "gemini-2.0", "gemini", "dev"))
    human = [_chunk(i, "human", "cs" if i < 5 else "mono", split="train") for i in range(20)]
    human.append(_chunk(60, "human", split="test"))
    for name, records in (("rednote_ai", ai), ("rednote_human", human)):
        (tmp_path / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records),
                                                encoding="utf-8")
    balanced = lab.training_records(("cs", "mono"), rednote="balanced")
    assert sum(r["provenance"] == "ai" for r in balanced) == 6
    assert sum(r["provenance"] == "human" and r["condition"] == "cs" for r in balanced) == 2
    assert sum(r["provenance"] == "human" and r["condition"] == "mono" for r in balanced) == 4
    assert all(r["split"] == "train" for r in balanced)
    every = lab.training_records(("cs", "mono"), rednote=True)
    assert sum(r["provenance"] == "human" for r in every) == 20
