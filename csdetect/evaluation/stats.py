"""Confidence intervals and paired tests (owner: Gunn; docs/research_plan.md, section 9).

With a few hundred test posts per condition, differences smaller than
about 0.05 AUROC cannot be told apart, so every number is reported with
an interval. All functions are still to be written; scipy and statsmodels
already provide the tests.
"""

from __future__ import annotations

from typing import Callable, Sequence


def bootstrap_ci(
    statistic: Callable[[Sequence[dict]], float],
    records: Sequence[dict],
    n_resamples: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Bootstrap interval for ``statistic``, resampling whole groups.

    Resample by ``group_id``, so that a human post and the AI texts made
    from it are always drawn together.
    """
    raise NotImplementedError


def paired_score_test(cs_scores: Sequence[float], mono_scores: Sequence[float]) -> dict[str, float]:
    """Does the score change when the same content is code-switched?

    Wilcoxon signed-rank test (two-sided) on the differences ``cs - mono``.
    Keys: median_difference, statistic, p_value. Run it separately for
    human pairs and for AI pairs: a higher score harms human writers, a
    lower score helps AI text pass.
    """
    raise NotImplementedError


def paired_decision_test(cs_flagged: Sequence[bool], mono_flagged: Sequence[bool]) -> dict[str, float]:
    """McNemar's exact test on paired decisions (flagged as AI or not) at a fixed threshold."""
    raise NotImplementedError


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values, because we test about ten detectors at once."""
    raise NotImplementedError
