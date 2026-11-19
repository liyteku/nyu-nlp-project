"""Word trigram language model, written from scratch (owner: Lewis).

One of the two components we implement ourselves with course methods
(docs/research_plan.md, section 8). The detector uses it for each text's
surprisal statistics (feature group G2) and for the surprisal at switch
points (group G3, see ``csdetect.lm.surprisal``).

Training data: human posts that are NOT in any split, such as the Weibo
posts and Reddit comments we did not select. They are all human-written, so
training needs no provenance labels, and no test text is ever seen.

Still to write: ``fit`` and ``prob``. ``surprisals`` and ``perplexity`` are
built on top of ``prob``. tests/test_lm.py describes the expected
behaviour; those tests are skipped until ``fit`` is written.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

BOS, EOS, UNK = "<s>", "</s>", "<unk>"


class TrigramLM:
    """Word trigram model with smoothing.

    Usage::

        lm = TrigramLM(smoothing="add_k", k=0.1).fit(token_lists)
        lm.perplexity(tokens)   # one number per text
        lm.surprisals(tokens)   # one number per token, in bits

    Start with add-k smoothing, then try interpolation or Kneser-Ney and keep
    whichever gives the lowest perplexity on the dev split's human posts.
    """

    def __init__(self, smoothing: str = "add_k", k: float = 1.0, min_count: int = 2):
        self.smoothing = smoothing
        self.k = k
        self.min_count = min_count
        self.vocab: set[str] = set()  # known words plus UNK and EOS (not BOS)

    def fit(self, sentences: Iterable[Sequence[str]]) -> TrigramLM:
        """Count unigrams, bigrams and trigrams in the training texts.

        Each text is a list of tokens. Words seen fewer than ``min_count``
        times are replaced by UNK. Pad every text with two BOS and one EOS.
        Fill ``self.vocab`` and return ``self``.
        """
        raise NotImplementedError

    def prob(self, word: str, context: tuple[str, str]) -> float:
        """Smoothed P(word | the two previous words); always greater than 0.

        Words that are not in the vocabulary, in ``word`` or in ``context``,
        are treated as UNK. For any context, the probabilities of all words
        in ``self.vocab`` must sum to 1.
        """
        raise NotImplementedError

    def surprisals(self, tokens: Sequence[str]) -> list[float]:
        """Surprisal -log2 P(token | two previous tokens) of each token, in bits."""
        context = (BOS, BOS)
        values = []
        for token in tokens:
            values.append(-math.log2(self.prob(token, context)))
            context = (context[1], token)
        return values

    def perplexity(self, tokens: Sequence[str]) -> float:
        """Perplexity of one text, counting the end-of-text token."""
        values = self.surprisals(list(tokens) + [EOS])
        return 2 ** (sum(values) / len(values))
