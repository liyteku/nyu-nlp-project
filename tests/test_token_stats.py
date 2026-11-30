"""Tests for the per-token zero-shot statistics (csdetect/offtheshelf/token_stats.py) on
synthetic numbers: the scores over all tokens follow zero_shot.py's formulas, and the
language-aware variants leave out the right tokens."""

import math

from csdetect.offtheshelf import token_stats as ts

STATS = {"logp": [-1.0, -6.0, -2.0, -3.0], "log_rank": [0.0, 3.0, 1.0, 1.0], "entropy": [1.0, 2.0, 1.5, 1.5],
         "mu": [-1.5, -2.0, -1.5, -2.5], "var": [1.0, 2.0, 1.0, 1.0], "latin": [False, True, False, False]}


def test_scores_over_all_tokens_follow_the_formulas():
    s = ts.likelihood_from_stats(STATS)
    assert s["log_likelihood"] == -3.0 and s["log_rank"] == -1.25 and s["entropy"] == -1.5
    assert s["lrr"] == 3.0 / 1.25
    assert math.isclose(s["fast_detectgpt"], (-12.0 + 7.5) / math.sqrt(5.0))


def test_variants_leave_out_latin_tokens():
    assert ts.keep_non_latin(STATS) == [True, False, True, True]
    assert ts.keep_non_latin_or_after(STATS) == [True, False, False, True]
    assert ts.likelihood_from_stats(STATS, ts.keep_non_latin)["log_likelihood"] == -2.0
    no_latin = {**STATS, "latin": [False] * 4}
    assert ts.likelihood_from_stats(no_latin, ts.keep_non_latin) == ts.likelihood_from_stats(no_latin)


def test_binoculars_and_short_texts():
    b = {"nll": [1.0, 5.0, 2.0], "xent": [2.0, 2.0, 2.0], "latin": [False, True, False]}
    assert ts.binoculars_from_stats(b) == -(8.0 / 3) / 2.0
    assert ts.binoculars_from_stats(b, ts.keep_non_latin) == -1.5 / 2.0
    assert ts.binoculars_from_stats({"nll": [1.0], "xent": [1.0], "latin": [False]}) is None
    assert ts.likelihood_from_stats(None)["fast_detectgpt"] is None
