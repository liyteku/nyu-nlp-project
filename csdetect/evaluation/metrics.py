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

All functions are still to be written.
"""

from __future__ import annotations

from typing import Sequence


def auroc(scores: Sequence[float], provenance: Sequence[str]) -> float:
    """Probability that a random AI text gets a higher score than a random human text."""
    raise NotImplementedError


def threshold_at_fpr(human_scores: Sequence[float], fpr: float = 0.05) -> float:
    """The threshold that flags a share ``fpr`` of these human texts. Use dev texts only."""
    raise NotImplementedError


def detection_scores(scores: Sequence[float], provenance: Sequence[str], threshold: float) -> dict[str, float]:
    """Scores at a fixed threshold.

    Keys: recall (share of AI texts flagged), precision, f1 (AI class),
    fpr (share of human texts flagged) and accuracy.
    """
    raise NotImplementedError


def coverage(scores: Sequence[float | None]) -> float:
    """Share of texts that got a score (not None)."""
    raise NotImplementedError
