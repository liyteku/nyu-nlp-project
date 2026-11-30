"""Agreement between two annotators (owner: Gunn; docs/annotation_guidelines.md).

Used for the three things we annotate: the code-switching level of
candidate posts (the rule against judges), the blind human-or-AI
judgments, and the spot check of the language tags.
"""

from __future__ import annotations

from collections import Counter
from typing import Hashable, Sequence


def cohen_kappa(labels_a: Sequence[Hashable], labels_b: Sequence[Hashable]) -> float:
    """Cohen's kappa for two annotators' labels of the same items.

    0 means agreement no better than chance, 1 means perfect agreement.
    When both annotators use a single label for every item, the chance
    agreement is 1 and kappa is undefined; this returns 1.0 if they agree
    on every item and 0.0 otherwise.
    """
    if len(labels_a) != len(labels_b):
        raise ValueError(f"got {len(labels_a)} and {len(labels_b)} labels")
    n = len(labels_a)
    if n == 0:
        raise ValueError("no items")
    observed = sum(a == b for a, b in zip(labels_a, labels_b)) / n
    counts_a, counts_b = Counter(labels_a), Counter(labels_b)
    expected = sum(counts_a[label] * counts_b[label] for label in counts_a) / (n * n)
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1 - expected)


def confusion_matrix(labels_a: Sequence[Hashable], labels_b: Sequence[Hashable]) -> dict:
    """Counts of (label of a, label of b) pairs."""
    if len(labels_a) != len(labels_b):
        raise ValueError(f"got {len(labels_a)} and {len(labels_b)} labels")
    return dict(Counter(zip(labels_a, labels_b)))
