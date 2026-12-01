"""v2 training mixes and the dev threshold rule (scripts/v2_lab.py), on synthetic records."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import v2_lab as L  # noqa: E402

FAMILIES = ("DeepSeek", "Qwen", "GPT", "Gemini", "GLM", "Kimi")


def record(i, provenance, platform, condition, fam=None, split="train"):
    meta = {"v2_platform": platform, "v2_pool": "test"}
    if fam:
        meta["family"] = fam
    return {"id": f"r{i}", "provenance": provenance, "condition": condition, "split": split, "text": f"t{i}",
            "meta": meta}


@pytest.fixture
def synthetic(monkeypatch):
    rs, i = [], 0
    for platform, n_h in (("weibo", 900), ("reddit", 120), ("xhs", 700), ("lccc", 300)):
        for cond in (("mono",) if platform == "lccc" else ("cs", "mono")):
            for _ in range(n_h):
                rs.append(record(i, "human", platform, cond))
                i += 1
            for fam in FAMILIES + ("Claude",):
                n_ai = 400 if fam == "DeepSeek" else (30 if fam == "Kimi" else 150)
                for _ in range(n_ai):
                    rs.append(record(i, "ai", platform, cond, fam))
                    i += 1
    monkeypatch.setattr(L, "_ALL", rs)
    monkeypatch.setattr(L, "CAP", 1000)
    return rs


def test_cells_balance_labels_and_share_humans(synthetic):
    monkeypatch_large = 1500
    L.LARGE_CAP = monkeypatch_large  # restored below; the synthetic cells hold up to 900 human texts per condition
    try:
        mixes = {v: L.training_mix(v) for v in L.VARIANTS}
    finally:
        L.LARGE_CAP = 8000
    humans = {v: sorted(r["id"] for r in m if r["provenance"] == "human") for v, m in mixes.items()}
    assert humans["balanced"] == humans["deepseek_only"] == humans["balanced_ls"] == humans["balanced_aug"]
    assert humans["balanced_large"] == humans["balanced_large_aug"]
    assert len(mixes["balanced_large"]) > len(mixes["balanced"])  # without the deepseek-only limit, more texts
    for v, mix in mixes.items():
        by = Counter((L.platform(r), r["condition"], r["provenance"]) for r in mix)
        for (p, c, prov), n in by.items():
            assert by[(p, c, "ai")] == by[(p, c, "human")]
        per_platform = Counter((L.platform(r), r["provenance"]) for r in mix)
        cap = monkeypatch_large if L.VARIANTS[v].get("large") else 1000
        assert all(n <= cap for n in per_platform.values())
        assert not any(L.family(r) == "Claude" for r in mix)  # held out
    assert {L.family(r) for r in mixes["deepseek_only"] if r["provenance"] == "ai"} == {"DeepSeek"}
    cells = Counter((L.platform(r), r["condition"]) for r in mixes["balanced"] if r["provenance"] == "ai")
    for (p, c), n in cells.items():
        fams = Counter(L.family(r) for r in mixes["balanced"] if r["provenance"] == "ai"
                       and L.platform(r) == p and r["condition"] == c)
        assert max(fams.values()) <= L.MAX_SHARE * n
        assert fams["Kimi"] == min(30, n // len(FAMILIES))  # a small family gives all it has, up to an equal share


def test_cs_cell_at_most_half(synthetic):
    sizes = L.cell_sizes(L.cells(L.load("train")))
    for p in ("weibo", "xhs"):
        assert sizes[(p, "cs")] <= 500
        assert sizes[(p, "cs")] + sizes[(p, "mono")] <= 1000


def test_quotas_even_and_capped():
    q = L.quotas({"a": 10, "b": 500, "c": 500, "d": 500, "e": 500}, 400)
    assert sum(q.values()) == 400 and q["a"] == 10 and max(q.values()) <= 100
    assert L.feasible({"a": 1000, "b": 1000, "c": 1000}, 900) <= 3  # three families cannot fill a real cell
    assert L.feasible({f: 100 for f in "abcdefgh"}, 2000) == 800  # all of them, none above a quarter


def test_balanced_threshold_flags_five_percent_per_platform():
    rng = np.random.default_rng(0)
    human = {"a": rng.normal(0, 1, 1000), "b": rng.normal(2, 1, 400)}
    t = L.balanced_threshold(human)
    weighted = np.mean([np.mean(x >= t) for x in human.values()])
    assert weighted <= 0.05 + 1e-9 and weighted > 0.045


@pytest.fixture
def small_world(monkeypatch, tmp_path):
    """Train and dev records whose AI texts share a marker word, with every path in a temp folder."""
    rs, i = [], 0
    for split, n in (("train", 60), ("dev", 30), ("test", 30)):
        for platform in ("weibo", "reddit", "xhs", "lccc"):
            for cond in (("mono",) if platform == "lccc" else ("cs", "mono")):
                for k in range(n):
                    words = ["今天", "天气", "不错"] + (["deadline"] if cond == "cs" else [])
                    rs.append({**record(i, "human", platform, cond, split=split), "text": "".join(words) + f"{k}人",
                               "tokens": words + [str(k), "人"]})
                    i += 1
                    for fam in FAMILIES:
                        if k % 3 == 0:
                            rs.append({**record(i, "ai", platform, cond, fam, split=split),
                                       "text": "".join(words) + f"{k}综上所述", "tokens": words + [str(k), "综上所述"]})
                            i += 1
    monkeypatch.setattr(L, "_ALL", rs)
    monkeypatch.setattr(L, "CAP", 200)
    for name, sub in (("MODELS", "models"), ("SCORES", "scores"), ("RESULTS", "results")):
        monkeypatch.setattr(L, name, tmp_path / sub)
    (tmp_path / "results").mkdir()
    monkeypatch.setattr(L, "surprisals_for", lambda records: {r["id"]: [5.0] * len(L.with_tokens(r)["tokens"])
                                                              for r in records})
    monkeypatch.setattr(L, "MAXENT", {"maxent": ("G1", "G2", "G3"), "maxent_G3": ("G3",)})
    monkeypatch.setattr(L, "PROBES", {"probe_length": ("length",)})
    monkeypatch.setattr(L, "L2_GRID", (1e-3, 1e-1))
    return rs


def test_maxent_trains_chooses_l2_on_dev_and_scores_again(small_world):
    info = L.train_maxent()
    assert set(info["configs"]) == {"maxent", "maxent_G3", "probe_length"}
    assert info["configs"]["maxent"]["l2"] in (1e-3, 1e-1)
    report = L.dev_report("maxent")
    assert report["auroc"] > 0.95  # the marker word gives the AI texts away
    dev = [r for r in L.load("dev") if L.platform(r) in L.IN_DOMAIN]
    cached = L.scores("maxent", "dev", dev)
    again = np.array(L.maxent_scorer("maxent")(dev))  # the saved model, reloaded
    assert np.allclose(cached, again, atol=1e-5)


def test_paired_compares_the_same_content():
    rs, x = [], []
    for g in range(50):
        for prov, version, score in (("human", "original", 0.2), ("human", "translation", 0.5),
                                     ("ai", "topic", 0.6), ("ai", "mono_rewrite", 0.9)):
            rs.append({"provenance": prov, "version": version, "meta": {"v2_group": f"B:{g}"}})
            x.append(score + g * 1e-3)
    out = L.paired(rs, np.array(x), 0.55)
    assert out["human"]["n"] == 50 and out["human"]["share_cs_lower"] == 1.0
    assert out["ai"]["flagged_cs"] == 1.0 and out["ai"]["flagged_mono"] == 1.0
    assert out["human"]["flagged_cs"] == 0.0 and out["human"]["p_value"] < 0.001


def test_final_run_and_report_on_synthetic_data(small_world, monkeypatch, tmp_path):
    import json

    L.train_maxent()
    for name in L.MAXENT:
        L.dev_report(name)
    (L.RESULTS / "choice.json").write_text(json.dumps({"chosen": "maxent", "eligible": []}), encoding="utf-8")
    report = L.final()
    assert set(report["detectors"]) == set(L.MAXENT)
    assert report["detectors"]["maxent"]["in_domain"]["auroc"] > 0.95
    with pytest.raises(SystemExit):  # the test sets are scored once
        L.final()
    import v2_report as R
    monkeypatch.setattr(R, "RESULTS", L.RESULTS)
    monkeypatch.setattr(sys, "argv", ["v2_report.py"])
    assert R.main() == 0
    summary = (L.RESULTS / "summary.md").read_text(encoding="utf-8")
    assert "Q2" in summary and "maxent: n-grams + trigram LM + code-switching" in summary and "Shortcut probes" not in summary


def test_labels_hold_no_text_and_no_training_split(small_world):
    import json

    n = L.export_labels()
    rows = [json.loads(line) for line in (L.RESULTS / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    assert n == len(rows) > 0
    assert {r["split"] for r in rows} == {"dev", "test"}
    assert not any("text" in r or "tokens" in r for r in rows)
    assert {r["provenance"] for r in rows} == {"human", "ai"}
    assert all(isinstance(r["chars"], int) and r["chars"] > 0 for r in rows)


def test_ensemble_standardizes_members_on_dev(small_world, monkeypatch):
    L.train_maxent()
    monkeypatch.setattr(L, "ENSEMBLES", {"ens_test": ("maxent", "maxent_G3")})
    report = L.dev_report("ens_test")
    assert report["auroc"] > 0.9 and report["mean_family_recall"] is not None
    assert {"balanced_accuracy", "f1_balanced", "worst_family_recall", "recall_1pct"} <= set(report)


def test_choice_prefers_detection_rate_then_auroc_then_simplicity():
    def r(recall, auroc, ok=True):
        return {"mean_family_recall": recall, "mean_family_auroc": auroc, "meets_conditions": ok, "threshold": 0.0}
    # balanced_aug detects more AI texts at the same false-positive rate: it wins despite a lower AUROC
    assert L.choose({"balanced": r(0.88, 0.977), "balanced_aug": r(0.91, 0.975)})["chosen"] == "balanced_aug"
    # within one point of recall, the higher AUROC decides
    assert L.choose({"balanced": r(0.905, 0.970), "balanced_large": r(0.91, 0.980)})["chosen"] == "balanced_large"
    # within one point and 0.005 of AUROC, the simpler variant
    assert L.choose({"balanced": r(0.905, 0.978), "ens_ft": r(0.91, 0.980)})["chosen"] == "balanced"
    # a variant that fails the conditions is not chosen while another meets them
    assert L.choose({"balanced": r(0.80, 0.95), "balanced_large": r(0.95, 0.99, ok=False)})["chosen"] == "balanced"
