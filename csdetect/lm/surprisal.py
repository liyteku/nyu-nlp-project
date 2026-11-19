"""Surprisal at switch points (Calvillo et al., 2020).

Calvillo et al. found that people tend to switch to English at words that
are surprising in context. Whether LLMs switch at such words too has not
been tested, which is why the gap between the two means below is one of
our code-switching features (docs/research_plan.md, section 8).

These helpers take per-token surprisals (from ``TrigramLM.surprisals``) and
per-token language tags (from ``csdetect.codeswitch.script_tags``), so they
work, and can be tested, without a trained model.
"""

from __future__ import annotations

from typing import Sequence

from csdetect.codeswitch import LANGUAGE_TAGS, switch_points


def switch_point_surprisal(surprisals: Sequence[float], tags: Sequence[str]) -> float | None:
    """Mean surprisal of the tokens where the language switches (None if it never does)."""
    _check_lengths(surprisals, tags)
    return _mean_at(surprisals, switch_points(tags))


def non_switch_surprisal(surprisals: Sequence[float], tags: Sequence[str]) -> float | None:
    """Mean surprisal of the other language tokens (zh, ko, en or mixed)."""
    _check_lengths(surprisals, tags)
    points = set(switch_points(tags))
    others = [i for i, tag in enumerate(tags) if tag in LANGUAGE_TAGS and i not in points]
    return _mean_at(surprisals, others)


def _mean_at(values: Sequence[float], indices: Sequence[int]) -> float | None:
    if not indices:
        return None
    return sum(values[i] for i in indices) / len(indices)


def _check_lengths(surprisals: Sequence[float], tags: Sequence[str]) -> None:
    if len(surprisals) != len(tags):
        raise ValueError(f"got {len(surprisals)} surprisals but {len(tags)} tags")
