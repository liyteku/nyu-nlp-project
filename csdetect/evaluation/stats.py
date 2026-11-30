"""Confidence intervals and paired tests (owner: Gunn; docs/research_plan.md, section 9).

With a few hundred test posts per condition, differences smaller than
about 0.05 AUROC cannot be told apart, so every number is reported with
an interval.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Callable, Sequence

import numpy as np
from scipy.stats import binomtest, rankdata, wilcoxon


def bootstrap_ci(
    statistic: Callable[[Sequence[dict]], float],
    records: Sequence[dict],
    n_resamples: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Bootstrap interval for ``statistic``, resampling whole groups.

    Resample by ``group_id``, so that a human post and the AI texts made
    from it are always drawn together. Returns the percentile interval;
    resamples where the statistic is undefined (it raises ValueError or
    returns NaN, e.g. no AI text drawn) are skipped.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[record["group_id"]].append(record)
    ids = sorted(groups)
    rng = random.Random(seed)
    values = []
    for _ in range(n_resamples):
        sample = []
        for group_id in rng.choices(ids, k=len(ids)):
            sample.extend(groups[group_id])
        try:
            value = statistic(sample)
        except ValueError:
            continue
        if value is not None and not np.isnan(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan")
    alpha = (1 - level) / 2
    return float(np.quantile(values, alpha)), float(np.quantile(values, 1 - alpha))


def paired_score_test(cs_scores: Sequence[float], mono_scores: Sequence[float]) -> dict[str, float]:
    """Does the score change when the same content is code-switched?

    Wilcoxon signed-rank test (two-sided) on the differences ``cs - mono``.
    Keys: n, median_difference, mean_difference, statistic, p_value, and
    the matched-pairs rank-biserial correlation as an effect size. Run it
    separately for human pairs and for AI pairs: a higher score harms human
    writers, a lower score helps AI text pass.
    """
    cs = np.asarray(cs_scores, dtype=float)
    mono = np.asarray(mono_scores, dtype=float)
    if cs.shape != mono.shape:
        raise ValueError("paired scores must have the same length")
    d = cs - mono
    nonzero = d[d != 0]
    result = {"n": int(len(d)), "median_difference": float(np.median(d)), "mean_difference": float(np.mean(d))}
    if len(nonzero) == 0:
        result.update(statistic=float("nan"), p_value=1.0, rank_biserial=0.0)
        return result
    test = wilcoxon(cs, mono, alternative="two-sided", zero_method="wilcox")
    ranks = rankdata(np.abs(nonzero))  # average ranks for ties in |d|
    r_plus, r_minus = ranks[nonzero > 0].sum(), ranks[nonzero < 0].sum()
    result.update(
        statistic=float(test.statistic), p_value=float(test.pvalue),
        rank_biserial=float((r_plus - r_minus) / (r_plus + r_minus)),
    )
    return result


def paired_decision_test(cs_flagged: Sequence[bool], mono_flagged: Sequence[bool]) -> dict[str, float]:
    """McNemar's exact test on paired decisions (flagged as AI or not) at a fixed threshold.

    Keys: n, cs_only (flagged only in the code-switched version), mono_only,
    rate_cs, rate_mono, rate_difference (cs - mono) and p_value (two-sided
    exact binomial test on the discordant pairs).
    """
    cs = np.asarray(cs_flagged, dtype=bool)
    mono = np.asarray(mono_flagged, dtype=bool)
    if cs.shape != mono.shape:
        raise ValueError("paired decisions must have the same length")
    b = int((cs & ~mono).sum())
    c = int((~cs & mono).sum())
    p = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5, alternative="two-sided").pvalue)
    return {
        "n": int(len(cs)), "cs_only": b, "mono_only": c,
        "rate_cs": float(cs.mean()) if len(cs) else float("nan"),
        "rate_mono": float(mono.mean()) if len(mono) else float("nan"),
        "rate_difference": float(cs.mean() - mono.mean()) if len(cs) else float("nan"),
        "p_value": p,
    }


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values, because we test about ten detectors at once."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()
