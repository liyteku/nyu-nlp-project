"""Tests for the evaluation code: splits, metrics, statistics, agreement."""

import math

import pytest

from csdetect.evaluation.agreement import cohen_kappa
from csdetect.evaluation.metrics import auroc, coverage, detection_scores, threshold_at_fpr
from csdetect.evaluation.splits import grouped_split
from csdetect.evaluation.stats import bootstrap_ci, holm, paired_decision_test, paired_score_test


def test_auroc():
    assert auroc([0.1, 0.2, 0.8, 0.9], ["human", "human", "ai", "ai"]) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], ["human", "human", "ai", "ai"]) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], ["human", "ai", "human", "ai"]) == 0.5
    assert auroc([1, 2, 3, 4], ["human", "ai", "human", "ai"]) == 0.75


def test_threshold_flags_at_most_the_share_of_human_texts():
    human = list(range(100))
    t = threshold_at_fpr(human, 0.05)
    assert sum(s >= t for s in human) == 5
    tied = [1.0] * 10 + [0.0] * 90
    t = threshold_at_fpr(tied, 0.05)
    assert sum(s >= t for s in tied) <= 5


def test_detection_scores():
    d = detection_scores([0.9, 0.8, 0.3, 0.7], ["ai", "ai", "ai", "human"], threshold=0.75)
    assert d["recall"] == pytest.approx(2 / 3) and d["fpr"] == 0.0 and d["precision"] == 1.0
    assert d["f1"] == pytest.approx(0.8)


def test_coverage():
    assert coverage([0.1, None, 0.3, float("nan")]) == 0.5


def test_cohen_kappa():
    assert cohen_kappa([0, 1, 2, 1], [0, 1, 2, 1]) == 1.0
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0
    assert math.isclose(cohen_kappa([1, 1, 1, 0], [1, 1, 0, 0]), 0.5)


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_paired_tests():
    r = paired_score_test([2, 3, 4, 5, 6, 7], [1, 1, 1, 1, 1, 1])
    assert r["median_difference"] == 3.5 and r["p_value"] < 0.05 and r["rank_biserial"] == 1.0
    m = paired_decision_test([True] * 8 + [False] * 2, [False] * 10)
    assert m["cs_only"] == 8 and m["mono_only"] == 0 and m["p_value"] < 0.01


def records(n_groups=50):
    out = []
    for g in range(n_groups):
        src = "weibo_senti_100k" if g % 2 else "reddit_china_irl"
        gid = f"x-{g:03d}"
        out.append({"id": gid, "group_id": gid, "block": "A", "source": src, "condition": "cs",
                    "version": "original", "provenance": "human", "score": g})
        out.append({"id": gid + ".topic.m", "group_id": gid, "block": "A", "source": src, "condition": "cs",
                    "version": "topic", "provenance": "ai", "score": g + 10})
    return out


def test_grouped_split_keeps_groups_together_and_is_reproducible():
    a = grouped_split(records(), seed=3)
    b = grouped_split(records(), seed=3)
    assert [r["split"] for r in a] == [r["split"] for r in b]
    by_group = {}
    for r in a:
        by_group.setdefault(r["group_id"], set()).add(r["split"])
    assert all(len(s) == 1 for s in by_group.values())
    counts = {s: sum(1 for r in a if r["split"] == s and r["version"] == "original") for s in ("train", "dev", "test")}
    assert counts == {"train": 30, "dev": 10, "test": 10}


def test_bootstrap_resamples_groups():
    recs = records()
    stat = lambda rs: auroc([r["score"] for r in rs], [r["provenance"] for r in rs])  # noqa: E731
    lo, hi = bootstrap_ci(stat, recs, n_resamples=200, seed=1)
    assert 0.5 < lo <= stat(recs) <= hi <= 1.0
