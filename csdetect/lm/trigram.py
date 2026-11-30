"""Word trigram language model, written from scratch (owner: Lewis).

One of the two components we implement ourselves with course methods
(docs/research_plan.md, section 8). The detector uses it for each text's
surprisal statistics (feature group G2) and for the surprisal at switch
points (group G3, see ``csdetect.lm.surprisal``).

Training data: human posts that are NOT in any split, such as the Weibo
posts and Reddit comments we did not select. They are all human-written, so
training needs no provenance labels, and no test text is ever seen.

Two kinds of smoothing:

``add_k``  P(w | u v) = (c(u v w) + k) / (c(u v) + k |V|)

``kn``     interpolated Kneser-Ney (Chen and Goodman, 1998, section 3):

    P3(w | u v) = max(c(u v w) - D3, 0) / c(u v .) + D3 N1+(u v .) / c(u v .) * P2(w | v)
    P2(w | v)   = max(N1+(. v w) - D2, 0) / N1+(. v .) + D2 N1+(v .)' / N1+(. v .) * P1(w)
    P1(w)       = max(N1+(. w) - D1, 0) / N1+(. .) + D1 |{w : N1+(. w) > 0}| / N1+(. .) / |V|

    where N1+(. v w) is the number of distinct words u before "v w" (a
    continuation count), N1+(v .)' the number of distinct w with
    N1+(. v w) > 0, and a context never seen in training falls back to
    the next lower order. The last term mixes in the uniform distribution
    over the vocabulary, so every word, UNK included, gets some probability.
    The discounts default to Ney's estimate D = n1 / (n1 + 2 n2) per order,
    from the counts of counts; a single ``discount`` can be given instead.

Both distributions sum to 1 over the vocabulary for every context.

Storage: tokens are mapped to integers, and every distinct trigram is one
int64 key in a sorted numpy array, so the model of a pool of about 15
million tokens fits in a few hundred MB.
"""

from __future__ import annotations

import pickle
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

BOS, EOS, UNK = "<s>", "</s>", "<unk>"
SMOOTHINGS = ("add_k", "kn")


class TrigramLM:
    """Word trigram model with smoothing.

    Usage::

        lm = TrigramLM(smoothing="kn").fit(token_lists)
        lm.perplexity(tokens)   # one number per text
        lm.surprisals(tokens)   # one number per token, in bits

    Start with add-k smoothing, then try interpolation or Kneser-Ney and keep
    whichever gives the lowest perplexity on the dev split's human posts.
    """

    def __init__(self, smoothing: str = "add_k", k: float = 1.0, min_count: int = 2,
                 discount: float | None = None):
        if smoothing not in SMOOTHINGS:
            raise ValueError(f"smoothing must be one of {SMOOTHINGS}")
        self.smoothing = smoothing
        self.k = k
        self.min_count = min_count
        self.discount = discount
        self.vocab: set[str] = set()  # known words plus UNK and EOS (not BOS)

    # ------------------------------------------------------------------ training

    def fit(self, sentences: Iterable[Sequence[str]]) -> TrigramLM:
        """Count unigrams, bigrams and trigrams in the training texts.

        Each text is a list of tokens. Words seen fewer than ``min_count``
        times are replaced by UNK. Pad every text with two BOS and one EOS.
        Fill ``self.vocab`` and return ``self``.
        """
        sentences = [list(s) for s in sentences]
        counts = Counter(token for s in sentences for token in s)
        words = sorted(w for w, c in counts.items() if c >= self.min_count and w not in (BOS, EOS, UNK))
        self._words = [UNK, EOS] + words          # ids 0 .. V-1
        self._index = {w: i for i, w in enumerate(self._words)}
        self.vocab = set(self._words)
        self._V = len(self._words)
        self._bos = self._V                        # BOS only ever appears in contexts
        self._B = self._V + 1                      # base for packing (u, v, w) into one int

        n_tokens = sum(len(s) + 1 for s in sentences)
        ids = np.empty(n_tokens + 2 * len(sentences), dtype=np.int64)
        pos = 0
        unk = self._index[UNK]
        for s in sentences:
            ids[pos] = ids[pos + 1] = self._bos
            pos += 2
            for token in s:
                ids[pos] = self._index.get(token, unk)
                pos += 1
            ids[pos] = self._index[EOS]
            pos += 1
        # Trigram (u, v, w) at every position whose w is not BOS.
        w_pos = np.flatnonzero(ids != self._bos)
        u, v, w = ids[w_pos - 2], ids[w_pos - 1], ids[w_pos]
        keys = (u * self._B + v) * self._B + w
        self.n_train_tokens = int(len(w_pos))
        self._build(keys)
        return self

    def _build(self, keys: np.ndarray) -> None:
        B = self._B
        tri, tri_count = np.unique(keys, return_counts=True)
        self._tri, self._tri_count = tri, tri_count.astype(np.int64)
        # Trigram contexts (u, v): total count and number of distinct w.
        ctx = tri // B
        self._ctx, starts = np.unique(ctx, return_index=True)
        self._ctx_total = np.add.reduceat(self._tri_count, starts)
        self._ctx_types = np.diff(np.append(starts, len(ctx)))
        # Continuation counts N1+(. v w): distinct u per (v, w).
        vw = tri % (B * B)
        self._vw, self._vw_cont = np.unique(vw, return_counts=True)
        # For the middle order: per v, N1+(. v .) and N1+(v .)'.
        v_of_vw = self._vw // B
        self._mid, starts = np.unique(v_of_vw, return_index=True)
        self._mid_total = np.add.reduceat(self._vw_cont, starts)
        self._mid_types = np.diff(np.append(starts, len(v_of_vw)))
        # Unigram continuation N1+(. w): distinct v per w.
        w_of_vw = self._vw % B
        self._uni_cont = np.bincount(w_of_vw, minlength=self._V)[: self._V].astype(np.int64)
        self._uni_total = int(self._uni_cont.sum())
        self._uni_types = int((self._uni_cont > 0).sum())
        # Discounts.
        if self.discount is not None:
            self._D = (self.discount,) * 3
        else:
            self._D = (_ney(self._uni_cont), _ney(self._vw_cont), _ney(self._tri_count))

    # ------------------------------------------------------------------ scoring

    def _ids(self, tokens: Sequence[str]) -> np.ndarray:
        unk = self._index[UNK]
        return np.array([self._bos if t == BOS else self._index.get(t, unk) for t in tokens], dtype=np.int64)

    def _probs(self, u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
        """P(w | u v) for arrays of ids."""
        B = self._B
        c_uvw = _lookup(self._tri, self._tri_count, (u * B + v) * B + w)
        c_uv = _lookup(self._ctx, self._ctx_total, u * B + v)
        if self.smoothing == "add_k":
            return (c_uvw + self.k) / (c_uv + self.k * self._V)
        D1, D2, D3 = self._D
        # Unigram level, mixed with uniform.
        p1 = (np.maximum(self._uni_cont[w] - D1, 0) + D1 * self._uni_types / self._V) / self._uni_total
        # Bigram (continuation) level.
        n_vw = _lookup(self._vw, self._vw_cont, v * B + w)
        n_v_total = _lookup(self._mid, self._mid_total, v)
        n_v_types = _lookup(self._mid, self._mid_types, v)
        seen_v = n_v_total > 0
        safe_v = np.where(seen_v, n_v_total, 1)
        p2 = np.where(seen_v, (np.maximum(n_vw - D2, 0) + D2 * n_v_types * p1) / safe_v, p1)
        # Trigram level.
        n_uv_types = _lookup(self._ctx, self._ctx_types, u * B + v)
        seen_uv = c_uv > 0
        safe_uv = np.where(seen_uv, c_uv, 1)
        return np.where(seen_uv, (np.maximum(c_uvw - D3, 0) + D3 * n_uv_types * p2) / safe_uv, p2)

    def prob(self, word: str, context: tuple[str, str]) -> float:
        """Smoothed P(word | the two previous words); always greater than 0.

        Words that are not in the vocabulary, in ``word`` or in ``context``,
        are treated as UNK. For any context, the probabilities of all words
        in ``self.vocab`` must sum to 1.
        """
        u, v = self._ids(context)
        (w,) = self._ids([word])
        if w == self._bos:
            raise ValueError("BOS is never predicted")
        return float(self._probs(np.array([u]), np.array([v]), np.array([w]))[0])

    def surprisals(self, tokens: Sequence[str]) -> list[float]:
        """Surprisal -log2 P(token | two previous tokens) of each token, in bits."""
        if not tokens:
            return []
        ids = np.concatenate([[self._bos, self._bos], self._ids(tokens)])
        probs = self._probs(ids[:-2], ids[1:-1], ids[2:])
        return (-np.log2(probs)).tolist()

    def perplexity(self, tokens: Sequence[str]) -> float:
        """Perplexity of one text, counting the end-of-text token."""
        values = self.surprisals(list(tokens) + [EOS])
        return 2 ** (sum(values) / len(values))

    def corpus_perplexity(self, texts: Iterable[Sequence[str]]) -> float:
        """Perplexity of a set of texts as one corpus (every token, EOS included)."""
        total, n = 0.0, 0
        for tokens in texts:
            values = self.surprisals(list(tokens) + [EOS])
            total += sum(values)
            n += len(values)
        return 2 ** (total / n)

    # ------------------------------------------------------------------ files

    def describe(self) -> dict:
        return {
            "smoothing": self.smoothing, "k": self.k, "min_count": self.min_count,
            "discount": self.discount, "discounts_used": list(self._D) if self.smoothing == "kn" else None,
            "vocabulary": self._V, "train_tokens": self.n_train_tokens, "trigram_types": int(len(self._tri)),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> TrigramLM:
        lm = cls.__new__(cls)
        with open(path, "rb") as f:
            lm.__dict__.update(pickle.load(f))
        return lm


def _lookup(keys: np.ndarray, values: np.ndarray, query: np.ndarray) -> np.ndarray:
    """values[i] where keys[i] == query, else 0 (keys sorted and unique)."""
    if len(keys) == 0:
        return np.zeros(len(query), dtype=np.int64)
    idx = np.searchsorted(keys, query)
    idx = np.minimum(idx, len(keys) - 1)
    return np.where(keys[idx] == query, values[idx], 0)


def _ney(counts: np.ndarray) -> float:
    """Ney's discount n1 / (n1 + 2 n2) from an array of counts (0.5 if undefined)."""
    n1 = int((counts == 1).sum())
    n2 = int((counts == 2).sum())
    if n1 + 2 * n2 == 0:
        return 0.5
    d = n1 / (n1 + 2 * n2)
    return min(max(d, 0.05), 0.95)
