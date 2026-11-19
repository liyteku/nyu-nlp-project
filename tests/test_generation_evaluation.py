"""Small pieces of the generation and evaluation code that are already written."""

from csdetect.evaluation.baselines import majority_baseline, perplexity_baseline
from csdetect.evaluation.splits import SPLIT_SHARES
from csdetect.generation import prompts


def test_prompts_fill_every_slot():
    for pair in ("zh-en", "ko-en"):
        filled = [
            prompts.describe_prompt(pair, "POST"),
            prompts.write_prompt(pair, "cs", "PLATFORM", "TOPIC", n_chars=30, n_english=2),
            prompts.write_prompt(pair, "mono", "PLATFORM", "TOPIC", n_chars=30),
            prompts.paraphrase_prompt(pair, "POST"),
        ]
        assert all("{" not in prompt and "}" not in prompt for prompt in filled)
        assert "POST" in filled[0] and "TOPIC" in filled[1] and "30" in filled[2]
    assert "TEXT" in prompts.mono_rewrite_prompt("zh-en", "TEXT")


def test_only_the_code_switched_prompt_asks_for_english():
    cs = prompts.write_prompt("zh-en", "cs", "微博", "TOPIC", n_chars=30, n_english=2)
    mono = prompts.write_prompt("zh-en", "mono", "微博", "TOPIC", n_chars=30)
    assert "语码转换" in cs and "语码转换" not in mono


def test_split_shares_add_up_and_only_block_a_trains():
    for block, shares in SPLIT_SHARES.items():
        assert abs(sum(shares) - 1.0) < 1e-9
        assert (shares[0] > 0) == (block == "A")


def test_baselines():
    assert majority_baseline(["human", "human", "ai"], 2) == ["human", "human"]
    assert majority_baseline(["human", "ai"], 1) == ["ai"]
    assert perplexity_baseline([120.0, 30.0]) == [-120.0, -30.0]  # lower perplexity, higher score
