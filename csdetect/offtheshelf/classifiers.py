"""Open detectors trained by others, from Hugging Face (owner: Gunn).

We run them as they are; we do not fine-tune them. Before trusting a
model's output, check which output index means "AI" on 20 texts we know
are human and 20 we know are AI (``check_direction``). This matters most
for the short-text Chinese model, whose model card is empty.

Weights are read from models/hf/<repo>/ when they are there (models/ is
git-ignored), otherwise from the Hugging Face hub.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_MODELS = REPO_ROOT / "models" / "hf"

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

# Index of the "AI" class in each two-class model's output, as stated by its
# config (id2label; AIGC_detector_zhv3short has none) and checked with ``check_direction``
# on the dev split by scripts/score_detectors.py (results/scores/meta.json).
AI_INDEX = {"hc3_roberta_zh": 1, "aigc_short_zh": 1}
MAX_LENGTH = {"hc3_roberta_zh": 512, "aigc_short_zh": 512, "desklib_en": 768}


def model_path(model_key: str) -> str:
    repo = MODELS[model_key]
    local = LOCAL_MODELS / repo
    return str(local) if (local / "config.json").exists() else repo


def _load(model_key: str, device: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = model_path(model_key)
    tokenizer = AutoTokenizer.from_pretrained(path)
    if model_key == "desklib_en":
        model = _desklib_model(path)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(path)
    model.to(device).eval()
    return tokenizer, model, torch


def _desklib_model(path: str):
    """The model class from the desklib model card: DeBERTa-v3, mean pooling,
    one linear output; sigmoid(output) is the probability of AI text."""
    import torch
    from torch import nn
    from transformers import AutoConfig, AutoModel, PreTrainedModel

    class DesklibAIDetectionModel(PreTrainedModel):
        config_class = AutoConfig

        def __init__(self, config):
            super().__init__(config)
            self.model = AutoModel.from_config(config)
            self.classifier = nn.Linear(config.hidden_size, 1)
            self.post_init()

        def forward(self, input_ids, attention_mask=None):
            hidden = self.model(input_ids, attention_mask=attention_mask)[0]
            mask = attention_mask.unsqueeze(-1).expand(hidden.size()).float()
            pooled = (hidden * mask).sum(1) / torch.clamp(mask.sum(1), min=1e-9)
            return self.classifier(pooled)

    return DesklibAIDetectionModel.from_pretrained(path)


def classifier_scores(texts: Sequence[str], model_key: str, batch_size: int = 32, device: str = "cuda") -> list[float | None]:
    """The model's probability that each text is AI-written."""
    tokenizer, model, torch = _load(model_key, device)
    scores: list[float | None] = [None] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        batch = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                          max_length=MAX_LENGTH.get(model_key, 512), return_tensors="pt").to(device)
        with torch.no_grad():
            if model_key == "desklib_en":
                probs = torch.sigmoid(model(batch["input_ids"], batch["attention_mask"]).squeeze(-1))
            else:
                logits = model(**batch).logits
                probs = torch.softmax(logits.float(), dim=-1)[:, AI_INDEX[model_key]]
        for i, p in zip(idx, probs.tolist()):
            scores[i] = float(p)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return scores


def check_direction(scores: Sequence[float], provenance: Sequence[str]) -> dict:
    """Mean score of known human and known AI texts: the "AI" index is right
    if AI texts get the higher mean."""
    human = [s for s, p in zip(scores, provenance) if p == "human" and s is not None]
    ai = [s for s, p in zip(scores, provenance) if p == "ai" and s is not None]
    return {"mean_human": sum(human) / len(human), "mean_ai": sum(ai) / len(ai),
            "direction_ok": sum(ai) / len(ai) > sum(human) / len(human)}
