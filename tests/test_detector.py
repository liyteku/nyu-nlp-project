"""Tests for our detector: features and the from-scratch logistic regression."""

import numpy as np
import pytest
from scipy import sparse

from csdetect.codeswitch import script_tags
from csdetect.data.tokenizer import tokenize
from csdetect.detector.classifier import LogisticRegression, MaxEntDetector
from csdetect.detector.features import (
    NgramVectorizer, codeswitch_features, lm_features, probe_features, strip_punctuation,
)


def test_logistic_regression_matches_the_optimum():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5))
    w_true = np.array([2.0, -1.0, 0.5, 0.0, 0.0])
    y = (rng.random(400) < 1 / (1 + np.exp(-(X @ w_true + 0.3)))).astype(int)
    model = LogisticRegression(l2=1e-4, max_iter=1000, tol=1e-10).fit(X, y)
    # at the optimum the gradient is zero: X^T (p - y) / n + l2 w = 0
    p = model.predict_proba(X)
    grad = X.T @ (p - y) / len(y) + 1e-4 * model.coef_
    assert np.max(np.abs(grad)) < 1e-5 and abs(np.mean(p - y)) < 1e-5
    assert np.sign(model.coef_[:3]).tolist() == [1.0, -1.0, 1.0]
    sparse_model = LogisticRegression(l2=1e-4, max_iter=1000, tol=1e-10).fit(sparse.csr_matrix(X), y)
    assert np.allclose(sparse_model.coef_, model.coef_, atol=1e-4)


def test_stronger_l2_shrinks_the_weights():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] > 0).astype(int)
    weak = LogisticRegression(l2=1e-3).fit(X, y)
    strong = LogisticRegression(l2=1.0).fit(X, y)
    assert np.linalg.norm(strong.coef_) < np.linalg.norm(weak.coef_)


def test_maxent_detector_scores_ai_higher():
    feats = [{"a": 1.0}, {"a": 1.2}, {"a": 0.0}, {"a": 0.1}]
    det = MaxEntDetector(l2=1e-2).fit(feats, ["ai", "ai", "human", "human"])
    s = det.score(feats)
    assert min(s[:2]) > max(s[2:])
    assert det.predict(feats, 0.5) == ["ai", "ai", "human", "human"]


def test_codeswitch_features():
    tokens = tokenize("我今天 meeting 太多了，晚上还要赶 deadline")
    tags = script_tags(tokens)
    f = codeswitch_features(tokens, tags, surprisals=[1.0] * len(tokens))
    assert f["cs_switches"] == 3 and f["cs_spans"] == 2 and f["cs_single_word_spans"] == 1.0
    assert f["cs_ends_english"] == 1.0 and f["cs_starts_english"] == 0.0
    n_lang = sum(t != "other" for t in tags)
    assert f["cs_cmi"] == pytest.approx(100 * (1 - (n_lang - 2) / n_lang))
    assert f["cs_switch_surprisal_gap"] == 0.0
    mono = codeswitch_features(["我", "很", "好"], ["zh", "zh", "zh"])
    assert mono["cs_cmi"] == 0.0 and mono["cs_first_switch"] == 1.0


def test_lm_and_probe_features():
    assert lm_features([1.0, 3.0]) == {"lm_mean": 2.0, "lm_max": 3.0, "lm_var": 1.0}
    assert probe_features("好！！", ["好", "！！"], ["zh", "other"], "format")["fmt_！"] == 2.0
    assert probe_features("好 ok", ["好", "ok"], ["zh", "en"], "english_share") == {"probe_english_share": 0.5}
    with pytest.raises(ValueError):
        probe_features("x", ["x"], ["en"], "nope")


def test_ngram_vectorizer_rows_are_unit_length():
    texts = ["我今天很忙", "我今天很闲", "他明天很忙"]
    vec = NgramVectorizer(min_df=1).fit(texts, [list(t) for t in texts])
    X = vec.transform(texts, [list(t) for t in texts])
    assert np.allclose(np.sqrt(X.multiply(X).sum(axis=1)).A.ravel(), 1.0)


def test_strip_punctuation_keeps_only_the_words():
    text = "晚上还得赶deadline了，累死……free, ok 第一行 第二行 3.5分"
    tokens = tokenize(text)
    surprisals = [float(i) for i in range(len(tokens))]
    stripped, kept, kept_s = strip_punctuation(text, tokens, surprisals)
    assert stripped == "晚上还得赶deadline了累死free ok第一行第二行35分"
    assert "，" not in kept and "……" not in kept and "," not in kept
    assert kept_s == [surprisals[i] for i, t in enumerate(tokens) if t not in ("，", "……", ",")]
    assert strip_punctuation("don't stop", ["don't", "stop"]) == ("dont stop", ["dont", "stop"], None)
