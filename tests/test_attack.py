"""Tests for the Q4 attack prompts and the checks and statistics of scripts/attack.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import attack  # noqa: E402
from csdetect.generation import attack_prompts as ap  # noqa: E402


def test_prompts_differ_only_by_the_code_switching_instruction():
    plain = ap.reply_prompt("plain", "微博", "今天的火锅太好吃了", 30)
    cs = ap.reply_prompt("cs", "微博", "今天的火锅太好吃了", 30)
    assert "30 字左右" in plain and "不要超过 40 字" in plain and "帖子：今天的火锅太好吃了\n\n请以" in plain
    assert "语码转换" in cs and "语码转换" not in plain
    assert cs.replace(ap._CS_INSTRUCTION, "").replace("表情、话题标签或翻译", "表情或话题标签") == plain
    assert "英文" in ap.edit_prompt("swap", "好吃") and "不要出现英文字母" in ap.edit_prompt("syn", "好吃")


def test_reply_checks():
    post = "今天的火锅太好吃了，下次还要再去"
    assert attack.check_reply("cs", post, 20)("这家店我也去过，味道真的很不错呢")[2] == "collapse"
    assert attack.check_reply("plain", post, 20)("这家店我也去过，味道真的很不错呢")[2] is None
    assert attack.check_reply("cs", post, 20)("这家店我也去过，味道真的很nice，下次一起")[2] is None
    assert attack.check_reply("plain", post, 20)(post)[2] == "copy"
    assert attack.check_reply("plain", post, 20)("好")[2] is not None


def test_edit_checks():
    plain = "这家店我也去过，味道真的很不错呢"
    assert attack.check_edit("syn", plain)(plain)[2] == "unchanged"
    assert attack.check_edit("syn", plain)("这家店我也去过，味道真的很nice呢")[2] == "not_mono"
    assert attack.check_edit("syn", plain)("这家馆子我也去过，味道确实很不错呢")[2] is None
    assert attack.check_edit("swap", plain)("这家店我也去过，味道真的很nice呢")[2] is None
    assert attack.check_edit("swap", plain)("这家馆子我也去过，味道确实很不错呢")[2] == "collapse"


def test_contrast_counts_flags_and_evasion():
    # (attack, plain) score pairs; threshold 0.5: plain flagged in 3 pairs, the attack in 1
    pairs = [(0.2, 0.9), (0.3, 0.8), (0.6, 0.7), (0.1, 0.2), (0.4, 0.3), (0.2, 0.1)]
    res = attack.contrast(pairs, {"mono": 0.5})
    d = res["decisions_mono"]
    assert (d["rate_cs"], d["rate_mono"]) == (round(1 / 6, 6), 0.5)
    assert (d["cs_only"], d["mono_only"]) == (0, 2)
    assert res["evasion_rate_mono"] == round(2 / 3, 4)
    assert res["scores"]["n"] == 6


def test_repeated_comment_label_is_removed():
    assert attack.strip_label("评论：这家店不错") == "这家店不错"
    assert attack.strip_label("  改好的评论: 这家店nice") == "这家店nice"
    assert attack.strip_label("我的评论：很好") == "我的评论：很好"
    assert attack.strip_label(None) is None


def test_small_p_values_are_kept():
    pairs = [(0.9, 0.1)] * 40   # every pair flagged only in the first version
    res = attack.contrast(pairs, {"mono": 0.5})
    assert 0 < res["decisions_mono"]["p_value"] < 1e-9


def test_translation_back_check():
    original = "这家店味道真的很nice，下次一起去"
    assert attack.check_back(original)("这家店味道真的很不错，下次一起去")[2] is None
    assert attack.check_back(original)("这家店味道真的很nice，下次一起去")[2] == "english_left"
    assert attack.check_back(original)("不错")[2] == "length"
