"""Open detectors trained by others, from Hugging Face (owner: Gunn).

We run them as they are; we do not fine-tune them. Before trusting a
model's output, check which output index means "AI" on 20 texts we know
are human and 20 we know are AI. This matters most for the short-text
Chinese model, whose model card is empty.
"""

from __future__ import annotations

from typing import Sequence

MODELS = {
    # Chinese, trained on the HC3 question-answer data; the best ready-made
    # detector on Chinese social-media posts in MultiSocial.
    "hc3_roberta_zh": "Hello-SimpleAI/chatgpt-detector-roberta-chinese",
    # Chinese, released in 2025 for short texts and newer generators.
    "aigc_short_zh": "yuchuantian/AIGC_detector_zhv3short",
    # English-trained: our deliberate "wrong language" baseline.
    "desklib_en": "desklib/ai-text-detector-v1.01",
    # Korean short comments (Block C only). Access must be requested.
    "xdac_ko": "keepsteady/XDAC_obs",
}


def classifier_scores(texts: Sequence[str], model_key: str) -> list[float | None]:
    """The model's probability that each text is AI-written. Still to write."""
    raise NotImplementedError
