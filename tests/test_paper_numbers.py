"""The helpers of scripts/paper_numbers.py: weighted AUROC and rates (the bootstrap's measures),
the paired attack comparison, and the number formats of paper/numbers.tex."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "paper_numbers", Path(__file__).resolve().parents[1] / "scripts" / "paper_numbers.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)


def _auc_by_pairs(s, ai):
    pos, neg = s[ai], s[~ai]
    return np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])


def test_weighted_auroc_matches_pair_counting_with_ties_and_weights():
    rng = np.random.default_rng(0)
    s = np.round(rng.normal(size=300), 1)  # rounded: many ties
    ai = rng.random(300) < 0.4
    _, u = np.unique(s, return_inverse=True)
    n_u = int(u.max()) + 1
    assert abs(P.wauc(u, n_u, np.ones(300), ai, ~ai) - _auc_by_pairs(s, ai)) < 1e-12
    # integer weights are the same as repeating the texts (a bootstrap resample)
    w = rng.integers(0, 3, 300)
    rep = np.repeat(np.arange(300), w)
    assert abs(P.wauc(u, n_u, w.astype(float), ai, ~ai) - _auc_by_pairs(s[rep], ai[rep])) < 1e-12


def test_weighted_rate_ignores_texts_outside_the_mask_and_zero_weights():
    flag = np.array([1, 0, 1, 1], dtype=bool)
    mask = np.array([True, True, True, False])
    assert P.wrate(flag, np.array([1.0, 1.0, 0.0, 5.0]), mask) == 0.5
    assert np.isnan(P.wrate(flag, np.zeros(4), mask))


def test_attacks_pair_each_comment_with_the_plain_one_on_the_same_post(monkeypatch):
    rows, scores = [], {}
    for g in range(30):
        for fam in ("A", "B"):
            for cond, s in (("plain", 1.0), ("cs", 0.0 if fam == "A" else 1.0), ("swap", 1.0), ("syn", 1.0),
                            ("humanize", 1.0), ("humanize_gemma4", 0.0)):
                i = f"{g}-{fam}-{cond}"
                rows.append({"id": i, "group": f"Q:{g}", "family": fam, "attack_condition": cond})
                scores[i] = s
    monkeypatch.setattr(P, "DETECTORS", ("x",))
    monkeypatch.setattr(P, "scores", lambda name, split, ids, dev_ids: np.array([scores[i] for i in ids]))
    out = P.attacks(rows, {"x": {"threshold": 0.5}}, [])["x"]
    assert out["cs"]["n"] == 60 and abs(out["cs"]["diff"] + 0.5) < 1e-12  # family A's cs comments all evade
    assert out["swap"]["diff"] == 0 and out["humanize_gemma4"]["diff"] == -1
    assert out["cs"]["lo"] <= out["cs"]["diff"] <= out["cs"]["hi"]


def test_number_formats():
    assert P.signed(-0.0371) == "$-$3.7" and P.signed(0.0029, 3, 1) == "+0.003" and P.signed(0.0) == "0.0"
    assert P.interval(-0.056, -0.018, sign=True) == "[$-$5.6, $-$1.8]"
    assert P.interval(0.9792, 0.9829, 3, 1) == "[0.979, 0.983]"
    assert P.pct(0.9061) == "90.6" and P.num(None) == P.MISSING and P.count(13815) == "13,815"
    assert P.pval(0.0141) == "0.014" and P.pval(7.6e-10) == r"$8\times10^{-10}$" and P.pval(0.12) == "0.12"
