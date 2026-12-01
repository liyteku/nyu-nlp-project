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


def test_platt_class_weights_remove_the_prior():
    rng = np.random.default_rng(1)
    z = np.concatenate([rng.normal(1, 1, 3000), rng.normal(-1, 1, 1000)])  # three AI texts per human one
    y = np.concatenate([np.ones(3000), np.zeros(1000)])
    w = np.where(y == 1, 4000 / 6000, 4000 / 2000)
    a, b = app.platt(z, y, w)
    assert abs(b) < 0.1  # equal priors: the midpoint between the classes maps to one half


def test_platt_converges_on_wide_margins():
    # v2 scores are logit margins (dev: about -8 to 11, most texts far from the boundary, a few
    # overlapping); Newton's method from a unit slope diverged on such scores and mapped every score
    # above about 0 to an AI probability above 99%
    rng = np.random.default_rng(3)
    human = np.concatenate([rng.normal(-4, 1.5, 5700), rng.normal(4, 3, 300)])
    ai = np.concatenate([rng.normal(9.8, 0.5, 7200), rng.normal(2, 3, 800)])
    z, y = np.concatenate([human, ai]), np.concatenate([np.zeros(6000), np.ones(8000)])
    w = np.where(y == 1, 14000 / 16000, 14000 / 12000)
    a, b = app.platt(z, y, w)
    p = 1 / (1 + np.exp(-(a * z + b)))
    assert 0.2 < a < 2 and abs(np.sum(w * (p - y))) < 1e-3 * len(z)  # at the optimum the residuals cancel
    assert 1 / (1 + np.exp(-(a * -4 + b))) < 0.05 and 1 / (1 + np.exp(-(a * 9.8 + b))) > 0.95


def test_draw_examples_covers_every_category_from_different_groups():
    pools = {
        ("ai", "cs"): {"weibo": {"DeepSeek-V4.1-Flash": [("a1", "Weibo-style post", False)]},
                       "xhs": {"Claude Haiku 5.5": [("a2", "Xiaohongshu note", True)],
                               "GPT-6 Luna": [("a3", "Xiaohongshu note", False)]}},
        ("ai", "mono"): {"lccc": {"Gemma 4 E4B": [("b1", "reply to a Weibo post", False)]},
                         "attack-humanize": {"DeepSeek-V4.1-Flash": [("b2", "comment rewritten to sound human", False)]}},
        ("human", "cs"): {"douban": {"": [("c1", "Douban film review (never trained on)", False)]},
                          "weibo": {"": [("c2", "Weibo post", False)]}},
        ("human", "mono"): {"lccc": {"": [("d1", "Weibo reply", False)]}, "xhs": {"": [("d2", "Xiaohongshu note", False)]}},
    }
    rng = app.random.Random(0)
    picks = app.draw_examples(pools, 8, rng)
    cats = [(p["provenance"], p["condition"]) for p in picks]
    assert len(picks) == 8 and all(cats.count(c) == 2 for c in pools)
    for c in pools:  # two picks of a category come from its two groups, so their texts differ
        assert len({p["text"] for p in picks if (p["provenance"], p["condition"]) == c}) == 2
    claude = [p for p in picks if p["model"] == "Claude Haiku 5.5"]
    assert all(p["unseen"] and p["kind"] == "Xiaohongshu note" for p in claude)
    assert not any(p["unseen"] for p in picks if p["model"] != "Claude Haiku 5.5")
    one = app.draw_examples(pools, 1, rng)
    assert len(one) == 1 and one[0]["kind"]
    assert app.draw_examples({}, 8, rng) == []


def test_model_names():
    assert app.model_name("api.deepseek.com/deepseek-flash (DeepSeek-V4.1-Flash)") == "DeepSeek-V4.1-Flash"
    assert app.model_name("deepseek-v4.1-flash") == "DeepSeek-V4.1-Flash"
    assert app.model_name("lmstudio-community/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf") == "Qwen3.5-4B"
    assert app.model_name("qwen3.8-flash") == "Qwen3.8-Flash" and app.model_name("glm-5.3-flash") == "GLM-5.3-Flash"
    assert app.model_name("seed-2.0-mini") == "Seed 2.0 Mini (Doubao)" and app.model_name("claude-3.5-haiku") == "Claude 3.5 Haiku"
    assert app.model_name("gpt-4o") == "GPT-4o" and app.model_name("qwen2.5") == "Qwen2.5"
    assert app.model_name("qwen-2.5") == "Qwen2.5" and app.model_name("gpt-6-luna") == "GPT-6 Luna"
    assert app.model_name("gemini-2.5") == "Gemini 2.5" and app.model_name("") == "unknown model"


def test_verdict_bands():
    t5, t1 = 0.55, 0.70
    assert app.verdict(0.71, t5, t1, 0.97) == "ai"
    assert app.verdict(0.60, t5, t1, 0.70) == "maybe"
    assert app.verdict(0.50, t5, t1, 0.40) == "unsure"
    assert app.verdict(0.30, t5, t1, 0.05) == "human"
