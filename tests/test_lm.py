"""Tests for the language-model code.

The TrigramLM tests describe what fit() and prob() should do; they are
skipped until fit() is written.
"""

import math

import pytest

from csdetect.lm.surprisal import non_switch_surprisal, switch_point_surprisal
from csdetect.lm.trigram import BOS, TrigramLM

TRAIN = [
    ["我", "今天", "很", "忙"],
    ["我", "今天", "有", "meeting"],
    ["today", "is", "busy"],
]


def test_switch_point_surprisal():
    tags = ["zh", "zh", "en", "other", "zh"]  # switch points: 2 and 4
    surprisals = [1.0, 2.0, 8.0, 5.0, 6.0]
    assert switch_point_surprisal(surprisals, tags) == 7.0
    assert non_switch_surprisal(surprisals, tags) == 1.5
    assert switch_point_surprisal([1.0, 2.0], ["zh", "zh"]) is None


def test_surprisals_and_tags_must_align():
    with pytest.raises(ValueError):
        switch_point_surprisal([1.0], ["zh", "en"])


def fitted_lm(**kwargs):
    try:
        return TrigramLM(**kwargs).fit(TRAIN)
    except NotImplementedError:
        pytest.skip("TrigramLM.fit is not written yet")


@pytest.mark.parametrize("context", [(BOS, BOS), ("我", "今天"), ("never", "seen")])
def test_probabilities_sum_to_one(context):
    lm = fitted_lm(min_count=1, k=0.5)
    assert math.isclose(sum(lm.prob(w, context) for w in lm.vocab), 1.0, rel_tol=1e-6)


def test_unknown_words_get_some_probability():
    lm = fitted_lm(min_count=1)
    assert lm.prob("unseen-word", ("我", "今天")) > 0


def test_seen_order_is_less_surprising_than_shuffled():
    lm = fitted_lm(min_count=1)
    assert lm.perplexity(["我", "今天", "很", "忙"]) < lm.perplexity(["忙", "很", "今天", "我"])


def test_one_surprisal_per_token():
    lm = fitted_lm(min_count=1)
    assert len(lm.surprisals(["我", "今天", "有", "meeting"])) == 4


@pytest.mark.parametrize("context", [(BOS, BOS), ("我", "今天"), ("today", "is"), ("never", "seen")])
@pytest.mark.parametrize("discount", [None, 0.3, 0.9])
def test_kneser_ney_probabilities_sum_to_one(context, discount):
    lm = fitted_lm(smoothing="kn", min_count=1, discount=discount)
    assert math.isclose(sum(lm.prob(w, context) for w in lm.vocab), 1.0, rel_tol=1e-9)


def test_kneser_ney_with_unk_sums_to_one_and_prefers_seen_order():
    lm = fitted_lm(smoothing="kn", min_count=2)  # most words become UNK
    for context in [(BOS, BOS), ("我", "今天"), ("<unk>", "<unk>")]:
        assert math.isclose(sum(lm.prob(w, context) for w in lm.vocab), 1.0, rel_tol=1e-9)
    lm = fitted_lm(smoothing="kn", min_count=1)
    assert lm.prob("unseen-word", ("我", "今天")) > 0
    assert lm.perplexity(["我", "今天", "很", "忙"]) < lm.perplexity(["忙", "很", "今天", "我"])


@pytest.mark.parametrize("smoothing", ["add_k", "kn"])
def test_surprisals_match_prob(smoothing):
    lm = fitted_lm(smoothing=smoothing, min_count=1)
    tokens = ["我", "今天", "有", "meeting", "unseen"]
    expected, context = [], (BOS, BOS)
    for token in tokens:
        expected.append(-math.log2(lm.prob(token, context)))
        context = (context[1], token)
    assert lm.surprisals(tokens) == pytest.approx(expected)


def test_save_and_load(tmp_path):
    lm = fitted_lm(smoothing="kn", min_count=1)
    lm.save(tmp_path / "lm.pkl")
    loaded = TrigramLM.load(tmp_path / "lm.pkl")
    assert loaded.surprisals(["我", "今天", "很", "忙"]) == lm.surprisals(["我", "今天", "很", "忙"])
