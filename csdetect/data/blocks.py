"""Build the human side of Blocks A, B and C (owner: Lewis).

See docs/research_plan.md, section 5, for what each block is for, and
docs/data_format.md for the record format. Every record made here has
``provenance`` "human": the posts come from sources older than ChatGPT.
All functions are still to be written.
"""

from __future__ import annotations

from typing import Sequence


def make_human_record(post: dict, block: str, condition: str, cs_level: int | None = None) -> dict:
    """Turn one post (see ``csdetect.data.loaders``) into an original human record.

    Sets ``group_id`` to the post's own id, ``version`` to "original",
    ``text_raw`` to the anonymized text and ``text`` to the normalized text.
    """
    raise NotImplementedError


def length_matched_sample(cs_records: Sequence[dict], mono_posts: Sequence[dict], seed: int = 0) -> list[dict]:
    """Pick monolingual posts whose lengths match the code-switched posts.

    For each source, sample as many monolingual posts (no Latin letters at
    all) as there are code-switched posts, with the same distribution of
    text length. These are the comparison posts of Blocks A and C.
    """
    raise NotImplementedError


def cap_sources(records: Sequence[dict], max_share: float = 0.5, seed: int = 0) -> list[dict]:
    """Drop posts at random so that no source has more than ``max_share`` of a block."""
    raise NotImplementedError


def calvillo_triples(posts: Sequence[dict]) -> list[dict]:
    """Block B: three human records per group (versions "original",
    "translation" and "control"), all with the same ``group_id``."""
    raise NotImplementedError
