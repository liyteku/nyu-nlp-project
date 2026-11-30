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

import random
from collections import defaultdict
from typing import Sequence

# (train, dev, test) share of the groups in each block
SPLIT_SHARES = {
    "A": (0.6, 0.2, 0.2),
    "B": (0.0, 0.2, 0.8),
    "C": (0.0, 1 / 3, 2 / 3),
}
SPLIT_NAMES = ("train", "dev", "test")


def assign_splits(originals: Sequence[dict], seed: int = 0) -> dict[str, str]:
    """Map each original post's id (= its group id) to a split.

    Groups are split separately within each (block, source, condition)
    stratum, so that sources and conditions keep the same proportions in
    every split. Within a stratum the group ids are sorted, shuffled with
    ``seed`` and cut at the cumulative shares, so the result depends only on
    the set of groups and the seed.
    """
    strata: dict[tuple, list[str]] = defaultdict(list)
    for record in originals:
        strata[(record["block"], record["source"], record["condition"])].append(record["id"])
    assignment = {}
    for (block, source, condition), ids in sorted(strata.items()):
        ids = sorted(ids)
        random.Random(f"{seed}/{block}/{source}/{condition}").shuffle(ids)
        shares = SPLIT_SHARES[block]
        bounds, total = [], 0.0
        for share in shares:
            total += share
            bounds.append(round(total * len(ids)))
        start = 0
        for name, end in zip(SPLIT_NAMES, bounds):
            for group_id in ids[start:end]:
                assignment[group_id] = name
            start = end
    return assignment


def grouped_split(records: Sequence[dict], seed: int = 0) -> list[dict]:
    """Return copies of ``records`` with ``split`` set, group by group.

    Uses the shares in ``SPLIT_SHARES`` for each block, keeps the result the
    same for the same seed, and keeps sources and conditions in the same
    proportions across the splits (see ``assign_splits``).
    """
    originals = [r for r in records if r.get("version") == "original"]
    assignment = assign_splits(originals, seed=seed)
    out = []
    for record in records:
        if record["group_id"] not in assignment:
            raise ValueError(f"{record['id']}: its group has no original post in these records")
        out.append(dict(record, split=assignment[record["group_id"]]))
    return out
