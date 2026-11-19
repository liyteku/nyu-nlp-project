"""The two simple baselines every detector must beat (owner: Gunn).

Both follow the convention of all detectors here: a higher score means
"more likely AI-written".
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence


def majority_baseline(train_provenance: Sequence[str], n: int) -> list[str]:
    """Predict the most frequent training label for ``n`` texts ("ai" on a tie)."""
    counts = Counter(train_provenance)
    label = "ai" if counts["ai"] >= counts["human"] else "human"
    return [label] * n


def perplexity_baseline(perplexities: Sequence[float]) -> list[float]:
    """Scores from perplexity under our trigram LM alone.

    AI text tends to be more predictable, so a lower perplexity gives a
    higher score. The threshold is set on the dev split like any other.
    """
    return [-p for p in perplexities]
