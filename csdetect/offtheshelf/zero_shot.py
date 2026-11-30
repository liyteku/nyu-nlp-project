"""Zero-shot detectors: scores from a language model, with no training (owner: Gunn).

Six scores: log-likelihood, log-rank, entropy and LRR (all from one forward
pass), Fast-DetectGPT, and Binoculars. Reference code: the Fast-DetectGPT
repository (https://github.com/baoguangsheng/fast-detect-gpt, MIT) and the
Binoculars repository (https://github.com/ahans30/Binoculars,
BSD-3-Clause); the formulas below follow them.

For a text x_1..x_n and a scoring model q, with every token scored given
the tokens before it (a BOS token is prepended when the tokenizer has one,
otherwise the first token is only context):

    log_likelihood  mean_t log q(x_t)                                 higher for AI text
    log_rank        -mean_t log rank_q(x_t)          (rank 1 = top)   AI text has lower ranks
    entropy         -mean_t H(q_t)                                    AI text has lower entropy
    lrr             -mean_t log q(x_t) / mean_t log rank_q(x_t)       Su et al. (2023)
    fast_detectgpt  (sum_t log q(x_t) - sum_t mu_t) / sqrt(sum_t var_t),
                    mu_t and var_t the mean and variance of log q(X) for X ~ q_t
                    (the analytic version, one model for sampling and scoring)
    binoculars      -( mean_t -log P(x_t) ) / ( mean_t sum_v O_t(v) (-log P_t(v)) ),
                    O the observer (base) and P the performer (instruct) model;
                    negated, because the raw Binoculars score is lower for AI text

Every score is turned so that higher means more AI-like; the directions
are the published ones and are checked on the dev split.

Scoring models: ``Qwen/Qwen2.5-1.5B`` and, as the performer of Binoculars,
``Qwen/Qwen2.5-1.5B-Instruct``, as in the plan; and a second pair from
another family, because one of our generators is a Qwen model and a
same-family scoring model may have an advantage (HANDOVER.md, section 3,
item 2). The scoring model is reported with every result. Published
thresholds do not carry over to another scoring model: all thresholds are
set on our dev split.

A 6 GB GPU cannot hold two 1.5B models in bfloat16 at once, so Binoculars
runs chunk by chunk: the observer's next-token distributions for a chunk
of texts are kept in CPU memory while the performer is on the GPU.
"""

from __future__ import annotations

import math
from typing import Sequence

SCORING_MODEL = "Qwen/Qwen2.5-1.5B"
BINOCULARS_SECOND_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SCORING_PAIRS = {
    "qwen25": (SCORING_MODEL, BINOCULARS_SECOND_MODEL),
}
LIKELIHOOD_SCORES = ("log_likelihood", "log_rank", "entropy", "lrr", "fast_detectgpt")
MAX_TOKENS = 256

_loaded: dict = {}


def _torch():
    import torch

    return torch


def load(model_id: str, device: str = "cuda"):
    """Tokenizer and model in bfloat16 (cached; only one model stays on the GPU)."""
    torch = _torch()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if model_id not in _loaded:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
        model.eval()
        _loaded[model_id] = (tokenizer, model)
    tokenizer, model = _loaded[model_id]
    for other_id, (_, other) in _loaded.items():
        if other_id != model_id and next(other.parameters()).device.type != "cpu":
            other.to("cpu")
    if next(model.parameters()).device.type != device:
        model.to(device)
        if device == "cuda":
            torch.cuda.empty_cache()
    return tokenizer, model


def unload_all() -> None:
    torch = _torch()
    _loaded.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _encode(tokenizer, text: str) -> list[int]:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"][:MAX_TOKENS]
    if tokenizer.bos_token_id is not None:
        ids = [tokenizer.bos_token_id] + ids
    return ids


TOKENS_PER_BATCH = 512  # keeps the float32 logits of a 150,000-word vocabulary within a 6 GB GPU


def _batches(n: int, size: int):
    for start in range(0, n, size):
        yield range(start, min(n, start + size))


def _token_batches(order: Sequence[int], lengths: Sequence[int], budget: int = TOKENS_PER_BATCH):
    """Consecutive groups of ``order`` (sorted by length) with at most
    ``budget`` padded tokens each (at least one text per group)."""
    batch: list[int] = []
    for i in order:
        if batch and (len(batch) + 1) * max(lengths[j] for j in batch + [i]) > budget:
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


def _forward(model, tokenizer, encoded: Sequence[list[int]]):
    """Logits (float32) for a batch of token lists, right-padded."""
    torch = _torch()
    device = next(model.parameters()).device
    width = max(len(ids) for ids in encoded)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    input_ids = torch.full((len(encoded), width), pad, dtype=torch.long)
    mask = torch.zeros((len(encoded), width), dtype=torch.long)
    for i, ids in enumerate(encoded):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        mask[i, : len(ids)] = 1
    with torch.no_grad():
        logits = model(input_ids=input_ids.to(device), attention_mask=mask.to(device)).logits
    return logits.float(), input_ids.to(device), mask.to(device)


def likelihood_scores(texts: Sequence[str], model_id: str = SCORING_MODEL) -> dict[str, list[float | None]]:
    """Five scores per text from one forward pass of the scoring model.

    Returns {"log_likelihood", "log_rank", "entropy", "lrr", "fast_detectgpt"},
    each a list with one score per text (None for a text with fewer than
    two scored tokens).
    """
    torch = _torch()
    tokenizer, model = load(model_id)
    out = {name: [None] * len(texts) for name in LIKELIHOOD_SCORES}
    encoded = [_encode(tokenizer, t) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: len(encoded[i]))
    for idx in _token_batches(order, [len(e) for e in encoded]):
        logits, input_ids, mask = _forward(model, tokenizer, [encoded[i] for i in idx])
        logits, labels, valid = logits[:, :-1], input_ids[:, 1:], mask[:, 1:].bool()
        logp = torch.log_softmax(logits, dim=-1)
        token_logp = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        rank = (logp > token_logp.unsqueeze(-1)).sum(-1) + 1
        p = logp.exp()
        entropy = -(p * logp).sum(-1)
        mu = (p * logp).sum(-1)
        var = (p * logp.square()).sum(-1) - mu.square()
        for row, i in enumerate(idx):
            v = valid[row]
            n = int(v.sum())
            if n < 2:
                continue
            ll = token_logp[row][v]
            lr = torch.log(rank[row][v].float())
            out["log_likelihood"][i] = float(ll.mean())
            out["log_rank"][i] = -float(lr.mean())
            out["entropy"][i] = -float(entropy[row][v].mean())
            mean_lr = float(lr.mean())
            out["lrr"][i] = float(-ll.mean() / mean_lr) if mean_lr > 0 else None
            out["fast_detectgpt"][i] = float((ll.sum() - mu[row][v].sum()) / math.sqrt(max(float(var[row][v].sum()), 1e-12)))
    return out


def fast_detectgpt_scores(texts: Sequence[str], model_id: str = SCORING_MODEL) -> list[float | None]:
    """Fast-DetectGPT score per text (analytic version, one model for sampling and scoring)."""
    return likelihood_scores(texts, model_id)["fast_detectgpt"]


def binoculars_scores(
    texts: Sequence[str], first_model: str = SCORING_MODEL, second_model: str = BINOCULARS_SECOND_MODEL,
    chunk_size: int = 96,
) -> list[float | None]:
    """Binoculars score per text, negated so that higher means more AI-like.

    ``first_model`` is the observer, ``second_model`` the performer; they
    must share a tokenizer. The observer's distributions for a chunk of
    texts are kept on the CPU in float16 while the performer runs.
    """
    torch = _torch()
    tok_o, _ = load(first_model)
    tok_p, _ = load(second_model)
    if tok_o.get_vocab() != tok_p.get_vocab():
        raise ValueError("Binoculars needs two models with the same tokenizer")
    encoded = [_encode(tok_o, t) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: len(encoded[i]))
    scores: list[float | None] = [None] * len(texts)
    lengths = [len(e) for e in encoded]
    for chunk in _batches(len(order), chunk_size):
        chunk_idx = [order[i] for i in chunk]
        batches = list(_token_batches(chunk_idx, lengths))
        observer_probs = []
        tok, model = load(first_model)
        for idx in batches:
            logits, _, _ = _forward(model, tok, [encoded[i] for i in idx])
            observer_probs.append(torch.softmax(logits[:, :-1], dim=-1).half().cpu())
            del logits
        tok, model = load(second_model)
        for bi, idx in enumerate(batches):
            logits, input_ids, mask = _forward(model, tok, [encoded[i] for i in idx])
            logp = torch.log_softmax(logits[:, :-1], dim=-1)
            labels, valid = input_ids[:, 1:], mask[:, 1:].bool()
            nll = -logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
            obs = observer_probs[bi].to(logp.device).float()
            width = min(obs.shape[1], logp.shape[1])
            x_ent = -(obs[:, :width] * logp[:, :width]).sum(-1)
            for row, i in enumerate(idx):
                v = valid[row][:width]
                if int(v.sum()) < 2:
                    continue
                ppl = float(nll[row][:width][v].mean())
                xppl = float(x_ent[row][v].mean())
                scores[i] = -ppl / xppl if xppl > 0 else None
            del obs
        del observer_probs
    return scores
