"""Detection metrics (owner: Gunn; docs/research_plan.md, section 9).

Inputs are always detector scores (higher = more AI-like) and provenance
labels ("human" or "ai"); "ai" is the positive class. For every detector
and data block we report:

1. AUROC, which needs no threshold.
2. With the threshold that flags 5% of the dev split's human posts: recall
   on AI texts, F1 for the AI class, and the false-positive rate actually
   measured on the test split's human posts.
3. For tools that come with their own threshold or verdict: the same
   numbers with the tool used as shipped.
4. Coverage: the share of texts the tool gave a score for.

A text is flagged as AI when its score is at least the threshold.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.stats import rankdata


def auroc(scores: Sequence[float], provenance: Sequence[str]) -> float:
    """Probability that a random AI text gets a higher score than a random
    human text (ties count one half): the Mann-Whitney U statistic over
    n_ai * n_human."""
    scores = np.asarray(scores, dtype=float)
    is_ai = np.asarray([p == "ai" for p in provenance])
    if len(scores) != len(is_ai):
        raise ValueError("scores and provenance differ in length")
    if np.isnan(scores).any():
        raise ValueError("scores contain NaN; drop texts without a score first (see coverage)")
    n_ai, n_human = int(is_ai.sum()), int((~is_ai).sum())
    if n_ai == 0 or n_human == 0:
        raise ValueError("AUROC needs both human and AI texts")
    ranks = rankdata(scores)
    u = ranks[is_ai].sum() - n_ai * (n_ai + 1) / 2
    return float(u / (n_ai * n_human))


def threshold_at_fpr(human_scores: Sequence[float], fpr: float = 0.05) -> float:
    """The threshold that flags a share ``fpr`` of these human texts. Use dev texts only.

    Returns the smallest threshold at which at most ``floor(fpr * n)`` of the
    n human scores are flagged (score >= threshold): just above the
    (k+1)-th highest human score, k = floor(fpr * n).
    """
    s = np.sort(np.asarray(human_scores, dtype=float))[::-1]
    k = int(np.floor(fpr * len(s) + 1e-9))
    if k >= len(s):
        return float("-inf")
    return float(np.nextafter(s[k], np.inf))


def detection_scores(scores: Sequence[float], provenance: Sequence[str], threshold: float) -> dict[str, float]:
    """Scores at a fixed threshold.

    Keys: recall (share of AI texts flagged), precision, f1 (AI class),
    fpr (share of human texts flagged) and accuracy.
    """
    scores = np.asarray(scores, dtype=float)
    is_ai = np.asarray([p == "ai" for p in provenance])
    flagged = scores >= threshold
    tp = int((flagged & is_ai).sum())
    fp = int((flagged & ~is_ai).sum())
    fn = int((~flagged & is_ai).sum())
    tn = int((~flagged & ~is_ai).sum())
    recall = tp / (tp + fn) if tp + fn else float("nan")
    precision = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    return {
        "recall": recall, "precision": precision, "f1": f1,
        "fpr": fp / (fp + tn) if fp + tn else float("nan"),
        "accuracy": (tp + tn) / len(scores) if len(scores) else float("nan"),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def coverage(scores: Sequence[float | None]) -> float:
    """Share of texts that got a score (not None and not NaN)."""
    if not scores:
        return float("nan")
    ok = sum(1 for s in scores if s is not None and not (isinstance(s, float) and np.isnan(s)))
    return ok / len(scores)
