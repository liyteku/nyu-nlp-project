"""Features for our detector (owner: Levi; docs/research_plan.md, section 8).

Every function takes inputs computed from the text alone (the text, its
tokens, language tags and surprisals) and returns a {feature name: value}
dict. No function may read ``provenance`` or any other record field: get
the inputs through ``csdetect.schema.detector_input``.

Feature groups, added one at a time in the ablation:

G1  n-grams          character 1-3 grams and word 1-2 grams, TF-IDF weighted
                     (``NgramVectorizer``, fitted on the training texts only)
G2  language model   mean, maximum and variance of token surprisal under
                     our own trigram LM (csdetect.lm.trigram)
G3  code-switching   computed from the script-rule language tags
                     (csdetect.codeswitch); see ``codeswitch_features``

Probes are not part of the detector. Each probe gets one kind of surface
information; if a probe alone separates human from AI texts on the dev
split, the data still has a shortcut that we must remove (section 10).
"""

from __future__ import annotations

import math
import unicodedata
from collections import Counter
from typing import Iterable, Sequence

import numpy as np
from scipy import sparse

from csdetect.codeswitch import LANGUAGE_TAGS, script_tags, switch_points
from csdetect.lm.surprisal import non_switch_surprisal, switch_point_surprisal

FEATURE_GROUPS = ("G1", "G2", "G3")
PROBES = ("length", "format", "english_share")


# --------------------------------------------------------------------------- G1

def ngram_counts(text: str, tokens: Sequence[str]) -> Counter:
    """Raw counts of character 1-3 grams of ``text`` and word 1-2 grams of ``tokens``."""
    counts: Counter = Counter()
    for n in (1, 2, 3):
        for i in range(len(text) - n + 1):
            counts["c:" + text[i:i + n]] += 1
    lowered = [t.lower() for t in tokens]
    for t in lowered:
        counts["w:" + t] += 1
    for a, b in zip(lowered, lowered[1:]):
        counts["w:" + a + " " + b] += 1
    return counts


def ngram_features(text: str, tokens: Sequence[str]) -> dict[str, float]:
    """G1 before weighting: raw n-gram counts (``NgramVectorizer`` applies TF-IDF)."""
    return dict(ngram_counts(text, tokens))


class NgramVectorizer:
    """TF-IDF over the n-grams of ``ngram_counts``, written out by hand.

    tf = 1 + log(count); idf = log((1 + N) / (1 + df)) + 1, from the
    training texts only; each row is scaled to unit length. N-grams seen in
    fewer than ``min_df`` training texts are dropped, and at most
    ``max_features`` of the most frequent are kept.
    """

    def __init__(self, min_df: int = 2, max_features: int = 50_000):
        self.min_df = min_df
        self.max_features = max_features

    def fit(self, texts: Sequence[str], token_lists: Sequence[Sequence[str]]) -> NgramVectorizer:
        df: Counter = Counter()
        for text, tokens in zip(texts, token_lists):
            df.update(set(ngram_counts(text, tokens)))
        kept = [g for g, n in df.items() if n >= self.min_df]
        kept.sort(key=lambda g: (-df[g], g))
        kept = kept[: self.max_features]
        self.vocabulary_ = {g: i for i, g in enumerate(kept)}
        n_docs = len(texts)
        self.idf_ = np.array([math.log((1 + n_docs) / (1 + df[g])) + 1 for g in kept])
        return self

    def transform(self, texts: Sequence[str], token_lists: Sequence[Sequence[str]]) -> sparse.csr_matrix:
        rows, cols, vals = [], [], []
        for r, (text, tokens) in enumerate(zip(texts, token_lists)):
            counts = ngram_counts(text, tokens)
            entries = [(self.vocabulary_[g], (1 + math.log(c)) * self.idf_[self.vocabulary_[g]])
                       for g, c in counts.items() if g in self.vocabulary_]
            norm = math.sqrt(sum(v * v for _, v in entries)) or 1.0
            for c, v in entries:
                rows.append(r)
                cols.append(c)
                vals.append(v / norm)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(len(texts), len(self.vocabulary_)))


# --------------------------------------------------------------------------- G2

def lm_features(surprisals: Sequence[float]) -> dict[str, float]:
    """G2: mean, maximum and variance of the per-token surprisals."""
    if not surprisals:
        return {"lm_mean": 0.0, "lm_max": 0.0, "lm_var": 0.0}
    values = np.asarray(surprisals, dtype=float)
    return {"lm_mean": float(values.mean()), "lm_max": float(values.max()), "lm_var": float(values.var())}


# --------------------------------------------------------------------------- G3

def codeswitch_features(
    tokens: Sequence[str], tags: Sequence[str], surprisals: Sequence[float] | None = None
) -> dict[str, float]:
    """G3: how the text code-switches.

    * share of English tokens, and the Code-Mixing Index of Das and Gambäck
      (2014): CMI = 100 * (1 - m / (n - u)), where n is the number of tokens,
      u the number of "other" tokens and m the number of tokens in the most
      frequent language; CMI = 0 if n = u
    * number of switch points and switch rate (csdetect.codeswitch)
    * English spans (runs of English tokens among the language tokens): how
      many, mean and maximum length, share of one-word spans
    * where the first switch is (share of the language tokens before it, 1
      if there is none); whether the text starts or ends in English
    * number of mixed tokens (English word plus Korean ending)
    * mean length of the English words
    * with ``surprisals``: mean surprisal at switch points minus mean
      surprisal elsewhere (csdetect.lm.surprisal; 0 without a switch)

    A single post has only a few language runs, so corpus-level measures
    such as burstiness are too unstable to use per post.
    """
    n = len(tags)
    language = [t for t in tags if t in LANGUAGE_TAGS]
    n_lang = len(language)
    counts = Counter(language)
    u = n - n_lang
    cmi = 0.0 if n == u else 100.0 * (1 - max(counts.values()) / (n - u))
    points = switch_points(tags)
    english = [tok for tok, tag in zip(tokens, tags) if tag == "en"]

    spans, run = [], 0
    for tag in language:
        if tag == "en":
            run += 1
        elif run:
            spans.append(run)
            run = 0
    if run:
        spans.append(run)

    lang_positions = [i for i, t in enumerate(tags) if t in LANGUAGE_TAGS]
    if points and lang_positions:
        first = lang_positions.index(points[0]) / n_lang
    else:
        first = 1.0
    features = {
        "cs_english_share": counts["en"] / n_lang if n_lang else 0.0,
        "cs_cmi": cmi,
        "cs_switches": float(len(points)),
        "cs_switch_rate": len(points) / n_lang if n_lang else 0.0,
        "cs_spans": float(len(spans)),
        "cs_span_mean": float(np.mean(spans)) if spans else 0.0,
        "cs_span_max": float(max(spans)) if spans else 0.0,
        "cs_single_word_spans": sum(1 for s in spans if s == 1) / len(spans) if spans else 0.0,
        "cs_first_switch": first,
        "cs_starts_english": float(bool(language) and language[0] == "en"),
        "cs_ends_english": float(bool(language) and language[-1] == "en"),
        "cs_mixed": float(counts["mixed"]),
        "cs_english_word_length": float(np.mean([len(t) for t in english])) if english else 0.0,
    }
    if surprisals is not None:
        at = switch_point_surprisal(surprisals, tags)
        rest = non_switch_surprisal(surprisals, tags)
        features["cs_switch_surprisal_gap"] = (at - rest) if at is not None and rest is not None else 0.0
    return features


# --------------------------------------------------------------------------- probes

PUNCTUATION = "，。！？、；：“”‘’（）《》【】…—,.!?;:'\"()[]~～"


def probe_features(text: str, tokens: Sequence[str], tags: Sequence[str], kind: str) -> dict[str, float]:
    """Features for one shortcut probe.

    ``kind`` is "length" (number of characters and tokens), "format"
    (counts of punctuation marks, spaces and repeated characters) or
    "english_share" (share of English tokens only).
    """
    if kind == "length":
        return {"len_chars": float(len(text)), "len_tokens": float(len(tokens)),
                "len_log_chars": math.log1p(len(text))}
    if kind == "format":
        features = {f"fmt_{mark}": float(text.count(mark)) for mark in PUNCTUATION}
        features["fmt_spaces"] = float(text.count(" "))
        features["fmt_repeats"] = float(sum(1 for a, b in zip(text, text[1:]) if a == b))
        features["fmt_fullwidth_share"] = (
            sum(text.count(m) for m in "，。！？；：（）") / max(1, sum(text.count(m) for m in PUNCTUATION))
        )
        features["fmt_ends_with_punct"] = float(bool(text) and text[-1] in PUNCTUATION)
        return features
    if kind == "english_share":
        n_lang = sum(1 for t in tags if t in LANGUAGE_TAGS)
        return {"probe_english_share": sum(1 for t in tags if t == "en") / n_lang if n_lang else 0.0}
    raise ValueError(f"unknown probe {kind!r}; expected one of {PROBES}")


# --------------------------------------------------------------------------- robustness

def is_punctuation_or_symbol(ch: str) -> bool:
    """True for characters of the Unicode categories P (punctuation) and S (symbols)."""
    return unicodedata.category(ch)[0] in "PS"


def _drop(ch: str) -> bool:
    return ch.isspace() or is_punctuation_or_symbol(ch)


def strip_punctuation(
    text: str, tokens: Sequence[str], surprisals: Sequence[float] | None = None
) -> tuple[str, list[str], list[float] | None]:
    """The text, tokens and surprisals without punctuation, symbols and spacing.

    Used for the robustness check of docs/research_plan.md, section 10: a
    detector trained on these inputs can only use the words. Punctuation and
    symbol characters (Unicode categories P and S) are removed from the text
    and from every token, and so is all whitespace, except that one space
    stays where whitespace separated two Latin letters or digits, so that
    English words stay apart ("free, ok" becomes "free ok", "3.5" becomes
    "35"). Tokens left empty are dropped with their surprisals. The
    surprisals of the other tokens are kept as they are, so they were still
    computed with the punctuation in the context.
    """
    out: list[str] = []
    gap = space = False
    for ch in text:
        if _drop(ch):
            gap = True
            space = space or ch.isspace()
            continue
        if gap and space and out and out[-1].isascii() and out[-1].isalnum() and ch.isascii() and ch.isalnum():
            out.append(" ")
        gap = space = False
        out.append(ch)
    kept_tokens, kept_surprisals = [], []
    for i, token in enumerate(tokens):
        stripped = "".join(ch for ch in token if not _drop(ch))
        if stripped:
            kept_tokens.append(stripped)
            if surprisals is not None:
                kept_surprisals.append(surprisals[i])
    return "".join(out), kept_tokens, (kept_surprisals if surprisals is not None else None)


def dense_features(
    text: str, tokens: Sequence[str], surprisals: Sequence[float] | None, groups: Iterable[str]
) -> dict[str, float]:
    """The dense (non-n-gram) features of the requested groups for one text."""
    tags = script_tags(tokens)
    features: dict[str, float] = {}
    groups = set(groups)
    if "G2" in groups:
        if surprisals is None:
            raise ValueError("G2 needs surprisals")
        features.update(lm_features(surprisals))
    if "G3" in groups:
        features.update(codeswitch_features(tokens, tags, surprisals))
    return features


def extract_features(
    text: str, tokens: Sequence[str], lm=None, groups: Sequence[str] = ("G1",)
) -> dict[str, float]:
    """All features of the requested groups for one text (G2 and G3 need ``lm``).

    G1 is returned as raw n-gram counts; the detector weights them with an
    ``NgramVectorizer`` fitted on the training texts.
    """
    surprisals = lm.surprisals(tokens) if lm is not None else None
    features = ngram_features(text, tokens) if "G1" in groups else {}
    features.update(dense_features(text, tokens, surprisals, [g for g in groups if g != "G1"]))
    return features
