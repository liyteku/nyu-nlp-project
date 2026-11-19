"""Zero-shot detectors: scores from a language model, with no training (owner: Gunn).

Six scores: log-likelihood, log-rank, entropy and LRR (all from one forward
pass), Fast-DetectGPT, and Binoculars. Reference code: the Fast-DetectGPT
repository (https://github.com/baoguangsheng/fast-detect-gpt) and the
Binoculars repository (https://github.com/ahans30/Binoculars); both accept
any Hugging Face model as the scoring model.

Scoring models: ``Qwen/Qwen2.5-1.5B`` and, as the second model of
Binoculars, ``Qwen/Qwen2.5-1.5B-Instruct``. They are small enough for a
free Colab GPU and cover Chinese, Korean and English, but nobody has
published results for them as scoring models. So try a second scoring
model on the dev split before fixing the choice, and name the scoring
model with every result. Published thresholds (for example those of
Binoculars) do not carry over to another scoring model: all thresholds
are set on our dev split.

Turn every score so that higher means more AI-like, and confirm each
direction on the dev split. All functions are still to be written.
"""

from __future__ import annotations

from typing import Sequence

SCORING_MODEL = "Qwen/Qwen2.5-1.5B"
BINOCULARS_SECOND_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def likelihood_scores(texts: Sequence[str], model_id: str = SCORING_MODEL) -> dict[str, list[float | None]]:
    """Four scores per text from one forward pass.

    Returns {"log_likelihood": [...], "log_rank": [...], "entropy": [...], "lrr": [...]}.
    """
    raise NotImplementedError


def fast_detectgpt_scores(texts: Sequence[str], model_id: str = SCORING_MODEL) -> list[float | None]:
    """Fast-DetectGPT score per text (analytic version, one model for sampling and scoring)."""
    raise NotImplementedError


def binoculars_scores(
    texts: Sequence[str], first_model: str = SCORING_MODEL, second_model: str = BINOCULARS_SECOND_MODEL
) -> list[float | None]:
    """Binoculars score per text, negated so that higher means more AI-like."""
    raise NotImplementedError
