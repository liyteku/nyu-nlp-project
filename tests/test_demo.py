"""The demo's pure helpers (demo/app.py): input splitting, calibration and verdicts. The detector
itself is not loaded here."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("demo_app", Path(__file__).resolve().parents[1] / "demo" / "app.py")
app = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(app)


def test_split_texts():
    assert app.split_texts("  a \n\n b\n", batch=True) == ["a", "b"]
    assert app.split_texts("  a \n b ", batch=False) == ["a \n b"]
    assert app.split_texts("   ", batch=False) == []
    assert len(app.split_texts("x\n" * 500, batch=True)) == app.MAX_TEXTS


def test_platt_recovers_a_logistic_model():
    rng = np.random.default_rng(0)
    z = rng.normal(size=20000)
    y = rng.random(20000) < 1 / (1 + np.exp(-(2.0 * z - 0.5)))
    a, b = app.platt(z, y)
    assert abs(a - 2.0) < 0.1 and abs(b + 0.5) < 0.1


def test_draw_examples_covers_every_category_from_different_groups():
    pools = {
        ("ai", "cs"): {"post": {"DeepSeek-V4.1-Flash": [("a1", "Weibo-style post")]},
                       "xhs": {"Claude Sonnet 4": [("a2", "Xiaohongshu note")], "GPT-4o": [("a3", "Xiaohongshu note")]}},
        ("ai", "mono"): {"comment": {"Gemma 4 E4B": [("b1", "comment under a Weibo post")]},
                         "humanized": {"DeepSeek-V4.1-Flash": [("b2", "comment rewritten to sound human")]}},
        ("human", "cs"): {"douban": {"": [("c1", "Douban movie review")]}, "weibo": {"": [("c2", "Weibo post")]}},
        ("human", "mono"): {"reply": {"": [("d1", "Weibo reply")]}, "xhs": {"": [("d2", "Xiaohongshu note")]}},
    }
    rng = app.random.Random(0)
    picks = app.draw_examples(pools, 8, rng)
    cats = [(p["provenance"], p["condition"]) for p in picks]
    assert len(picks) == 8 and all(cats.count(c) == 2 for c in pools)
    for c in pools:  # two picks of a category come from its two groups, so their texts differ
        assert len({p["text"] for p in picks if (p["provenance"], p["condition"]) == c}) == 2
    claude = [p for p in picks if p["model"] == "Claude Sonnet 4"]
    assert all(p["unseen"] and p["kind"] == "Xiaohongshu note" for p in claude)
    one = app.draw_examples(pools, 1, rng)
    assert len(one) == 1 and one[0]["kind"]
    assert app.draw_examples({}, 8, rng) == []


def test_model_names():
    assert app.model_name("api.deepseek.com/deepseek-flash (DeepSeek-V4.1-Flash)") == "DeepSeek-V4.1-Flash"
    assert app.model_name("lmstudio-community/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf") == "Qwen3.5-4B"
    assert app.model_name("gpt-4o") == "GPT-4o" and app.model_name("qwen2.5") == "Qwen2.5"
    assert app.model_name("gemini-2.5") == "Gemini 2.5" and app.model_name("") == "unknown model"


def test_verdict_bands():
    t5, t1 = 0.55, 0.70
    assert app.verdict(0.71, t5, t1, 0.97) == "ai"
    assert app.verdict(0.60, t5, t1, 0.70) == "maybe"
    assert app.verdict(0.50, t5, t1, 0.40) == "unsure"
    assert app.verdict(0.30, t5, t1, 0.05) == "human"
