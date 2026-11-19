"""Train/dev/test splits by group (owner: Gunn; docs/research_plan.md, section 5).

A group is one original human post and every text made from it (its AI
versions, its translation). All records of a group go to the same split,
so the same content never appears on both sides of a split.
``csdetect.schema.validate_records(check_groups=True)`` checks this.

Only Block A has a training part. Blocks B and C are used for evaluation
only: their dev part is for setting thresholds and choosing the scoring
model, their test part for the final numbers.

The test split is used once. Write it to its own file and do not open it
before the final run.
"""

from __future__ import annotations

from typing import Sequence

# (train, dev, test) share of the groups in each block
SPLIT_SHARES = {
    "A": (0.6, 0.2, 0.2),
    "B": (0.0, 0.2, 0.8),
    "C": (0.0, 1 / 3, 2 / 3),
}


def grouped_split(records: Sequence[dict], seed: int = 0) -> list[dict]:
    """Return copies of ``records`` with ``split`` set, group by group.

    Use the shares in ``SPLIT_SHARES`` for each block. Keep the result the
    same for the same seed, and keep sources and conditions in similar
    proportions across the splits. Still to write.
    """
    raise NotImplementedError
