"""Per-token statistics of the zero-shot scores, for Q4's mechanism analysis and the
language-aware variant of the zero-shot detectors (docs/research_plan.md, section 19).

``zero_shot.py`` (frozen with the main study) averages over every scored token. Here the
same forward passes keep one value per token, plus whether the token contains a Latin
letter, so that a score can be recomputed over any subset of the tokens:

    token_stats(texts, model_id)          log q(x_t), log rank, entropy, mu_t, var_t per token
    binoculars_token_stats(texts, o, p)   -log P(x_t) and the cross-entropy per token
    likelihood_from_stats(stats, keep)    the five scores of zero_shot.likelihood_scores
    binoculars_from_stats(stats, keep)    the Binoculars score of zero_shot.binoculars_scores

With every token kept, the scores equal those of ``zero_shot`` (a test checks this). The
language-aware variant keeps only the tokens without a Latin letter: an English word in a
Chinese sentence is a surprising token for any language model, which pushes a likelihood
score towards "human" whoever wrote the text. A text with no Latin letter gets exactly the
same score as before, so thresholds set on Chinese-only posts stay valid.
"""

from __future__ import annotations

import math
import re
from typing import Sequence

from csdetect.offtheshelf import zero_shot as zs

LATIN = re.compile(r"[A-Za-z]")
_latin_vocab: dict = {}


def latin_vocabulary(tokenizer):
    """A boolean tensor over the vocabulary: does the token's text contain a Latin letter?"""
    torch = zs._torch()
    key = id(tokenizer)
    if key not in _latin_vocab:
        size = max(len(tokenizer), max(tokenizer.get_vocab().values()) + 1)
        flags = [bool(LATIN.search(tokenizer.decode([i]))) for i in range(size)]
        _latin_vocab[key] = torch.tensor(flags, dtype=torch.bool)
    return _latin_vocab[key]


def token_stats(texts: Sequence[str], model_id: str = zs.SCORING_MODEL) -> list[dict | None]:
    """Per text, the per-token values behind the five likelihood scores (None for a text
    with fewer than two scored tokens): lists ``logp``, ``log_rank``, ``entropy``, ``mu``,
    ``var`` and ``latin`` (the scored token contains a Latin letter)."""
    torch = zs._torch()
    tokenizer, model = zs.load(model_id)
    is_latin = latin_vocabulary(tokenizer)
    out: list[dict | None] = [None] * len(texts)
    encoded = [zs._encode(tokenizer, t) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: len(encoded[i]))
    for idx in zs._token_batches(order, [len(e) for e in encoded]):
        logits, input_ids, mask = zs._forward(model, tokenizer, [encoded[i] for i in idx])
        logits, labels, valid = logits[:, :-1], input_ids[:, 1:], mask[:, 1:].bool()
        logp = torch.log_softmax(logits, dim=-1)
        token_logp = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        rank = (logp > token_logp.unsqueeze(-1)).sum(-1) + 1
        p = logp.exp()
        entropy = -(p * logp).sum(-1)
        mu = (p * logp).sum(-1)
        var = (p * logp.square()).sum(-1) - mu.square()
        latin = is_latin.to(labels.device)[labels.clamp(max=len(is_latin) - 1)]
        for row, i in enumerate(idx):
            v = valid[row]
            if int(v.sum()) < 2:
                continue
            out[i] = {"logp": token_logp[row][v].tolist(), "log_rank": torch.log(rank[row][v].float()).tolist(),
                      "entropy": entropy[row][v].tolist(), "mu": mu[row][v].tolist(), "var": var[row][v].tolist(),
                      "latin": latin[row][v].tolist()}
    return out


def binoculars_token_stats(texts: Sequence[str], first_model: str = zs.SCORING_MODEL,
                           second_model: str = zs.BINOCULARS_SECOND_MODEL, chunk_size: int = 96) -> list[dict | None]:
    """Per text, the per-token values behind Binoculars: ``nll`` (performer), ``xent``
    (observer against performer) and ``latin``."""
    torch = zs._torch()
    tok_o, _ = zs.load(first_model)
    tok_p, _ = zs.load(second_model)
    if tok_o.get_vocab() != tok_p.get_vocab():
        raise ValueError("Binoculars needs two models with the same tokenizer")
    is_latin = latin_vocabulary(tok_o)
    encoded = [zs._encode(tok_o, t) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: len(encoded[i]))
    lengths = [len(e) for e in encoded]
    out: list[dict | None] = [None] * len(texts)
    for chunk in zs._batches(len(order), chunk_size):
        chunk_idx = [order[i] for i in chunk]
        batches = list(zs._token_batches(chunk_idx, lengths))
        observer_probs = []
        tok, model = zs.load(first_model)
        for idx in batches:
            logits, _, _ = zs._forward(model, tok, [encoded[i] for i in idx])
            observer_probs.append(torch.softmax(logits[:, :-1], dim=-1).half().cpu())
            del logits
        tok, model = zs.load(second_model)
        for bi, idx in enumerate(batches):
            logits, input_ids, mask = zs._forward(model, tok, [encoded[i] for i in idx])
            logp = torch.log_softmax(logits[:, :-1], dim=-1)
            labels, valid = input_ids[:, 1:], mask[:, 1:].bool()
            nll = -logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
            obs = observer_probs[bi].to(logp.device).float()
            width = min(obs.shape[1], logp.shape[1])
            x_ent = -(obs[:, :width] * logp[:, :width]).sum(-1)
            latin = is_latin.to(labels.device)[labels.clamp(max=len(is_latin) - 1)]
            for row, i in enumerate(idx):
                v = valid[row][:width]
                if int(v.sum()) < 2:
                    continue
                out[i] = {"nll": nll[row][:width][v].tolist(), "xent": x_ent[row][v].tolist(),
                          "latin": latin[row][:width][v].tolist()}
            del obs
        del observer_probs
    return out


def keep_all(stats: dict) -> list[bool]:
    return [True] * len(stats["latin"])


def keep_non_latin(stats: dict) -> list[bool]:
    """Drop every token that contains a Latin letter."""
    return [not x for x in stats["latin"]]


def keep_non_latin_or_after(stats: dict) -> list[bool]:
    """Drop every token with a Latin letter and the first token after each run of them."""
    latin = stats["latin"]
    return [not latin[t] and not (t > 0 and latin[t - 1]) for t in range(len(latin))]


def likelihood_from_stats(stats: dict | None, keep=keep_all) -> dict[str, float | None]:
    """The five scores of ``zero_shot.likelihood_scores`` over the kept tokens (None when
    fewer than two are kept)."""
    names = zs.LIKELIHOOD_SCORES
    if stats is None:
        return dict.fromkeys(names)
    k = keep(stats)
    picked = {key: [x for x, kk in zip(stats[key], k) if kk] for key in ("logp", "log_rank", "entropy", "mu", "var")}
    n = len(picked["logp"])
    if n < 2:
        return dict.fromkeys(names)
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    mean_lr = mean(picked["log_rank"])
    return {
        "log_likelihood": mean(picked["logp"]),
        "log_rank": -mean_lr,
        "entropy": -mean(picked["entropy"]),
        "lrr": -mean(picked["logp"]) / mean_lr if mean_lr > 0 else None,
        "fast_detectgpt": (sum(picked["logp"]) - sum(picked["mu"])) / math.sqrt(max(sum(picked["var"]), 1e-12)),
    }


def binoculars_from_stats(stats: dict | None, keep=keep_all) -> float | None:
    if stats is None:
        return None
    k = keep(stats)
    nll = [x for x, kk in zip(stats["nll"], k) if kk]
    xent = [x for x, kk in zip(stats["xent"], k) if kk]
    if len(nll) < 2:
        return None
    ppl, xppl = sum(nll) / len(nll), sum(xent) / len(xent)
    return -ppl / xppl if xppl > 0 else None
