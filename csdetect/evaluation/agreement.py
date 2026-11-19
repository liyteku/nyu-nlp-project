"""Agreement between two annotators (owner: Gunn; docs/annotation_guidelines.md).

Used for the three things we annotate by hand: the code-switching level of
candidate posts, the blind human-or-AI judgments, and the spot check of
the language tags.
"""

from __future__ import annotations

from typing import Sequence


def cohen_kappa(labels_a: Sequence, labels_b: Sequence) -> float:
    """Cohen's kappa for two annotators' labels of the same items. Still to write.

    0 means agreement no better than chance, 1 means perfect agreement.
    """
    raise NotImplementedError
