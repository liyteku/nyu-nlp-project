"""Features for our detector (owner: Levi; docs/research_plan.md, section 8).

Every function takes inputs computed from the text alone (the text, its
tokens, language tags and surprisals) and returns a {feature name: value}
dict. No function may read ``provenance`` or any other record field: get
the inputs through ``csdetect.schema.detector_input``.

Feature groups, added one at a time in the ablation:

G1  n-grams          character 1-3 grams and word 1-2 grams (TF-IDF)
G2  language model   mean, maximum and variance of token surprisal under
                     our own trigram LM (csdetect.lm.trigram)
G3  code-switching   computed from the script-rule language tags
                     (csdetect.codeswitch); see ``codeswitch_features``

Probes are not part of the detector. Each probe gets one kind of surface
information; if a probe alone separates human from AI texts on the dev
split, the data still has a shortcut that we must remove (section 10).

All functions are still to be written.
"""

from __future__ import annotations

from typing import Sequence

FEATURE_GROUPS = ("G1", "G2", "G3")
PROBES = ("length", "format", "english_share")


def ngram_features(text: str, tokens: Sequence[str]) -> dict[str, float]:
    """G1: character 1-3 grams of ``text`` and word 1-2 grams of ``tokens``."""
    raise NotImplementedError


def lm_features(surprisals: Sequence[float]) -> dict[str, float]:
    """G2: mean, maximum and variance of the per-token surprisals."""
    raise NotImplementedError


def codeswitch_features(
    tokens: Sequence[str], tags: Sequence[str], surprisals: Sequence[float] | None = None
) -> dict[str, float]:
    """G3: how the text code-switches.

    Planned features:

    * share of English tokens, and the Code-Mixing Index of Das and Gambäck
      (2014): CMI = 100 * (1 - m / (n - u)), where n is the number of tokens,
      u the number of "other" tokens and m the number of tokens in the most
      frequent language; CMI = 0 if n = u
    * number of switch points and switch rate (csdetect.codeswitch)
    * English spans (runs of English tokens): how many, mean and maximum
      length, share of one-word spans
    * where the first switch is; whether the text starts or ends in English
    * number of mixed tokens (English word plus Korean ending)
    * mean length of the English words
    * with ``surprisals``: mean surprisal at switch points minus mean
      surprisal elsewhere (csdetect.lm.surprisal)

    A single post has only a few language runs, so corpus-level measures
    such as burstiness are too unstable to use per post.
    """
    raise NotImplementedError


def probe_features(text: str, tokens: Sequence[str], tags: Sequence[str], kind: str) -> dict[str, float]:
    """Features for one shortcut probe.

    ``kind`` is "length" (number of characters and tokens), "format"
    (counts of punctuation marks, spaces and repeated characters) or
    "english_share" (share of English tokens only).
    """
    raise NotImplementedError


def extract_features(
    text: str, tokens: Sequence[str], lm=None, groups: Sequence[str] = ("G1",)
) -> dict[str, float]:
    """All features of the requested groups for one text (G2 and G3 need ``lm``)."""
    raise NotImplementedError
