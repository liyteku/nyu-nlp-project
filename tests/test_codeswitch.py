from csdetect.codeswitch import (
    char_script,
    has_switch,
    script_tag,
    script_tags,
    switch_points,
    switch_rate,
    token_scripts,
)


def test_char_script():
    assert [char_script(c) for c in "中한aZ7!"] == ["han", "hangul", "latin", "latin", "digit", "other"]
    assert char_script("Ａ") == "latin"  # full-width letter
    assert char_script("ㅋ") == "hangul"


def test_token_scripts():
    assert token_scripts("deadline이라서") == {"latin", "hangul"}
    assert token_scripts("101") == set()


def test_script_tags():
    tokens = ["今天", "오늘", "meeting", "deadline이라서", "，", "101", "ㅠㅠ"]
    assert script_tags(tokens) == ["zh", "ko", "en", "mixed", "other", "other", "ko"]


def test_script_rule_treats_every_latin_word_as_english():
    # Known limits of the rule; the spot check in the annotation guidelines measures them.
    assert script_tag("Taipei") == "en"
    assert script_tag("KTV") == "en"
    assert script_tag("jiayou") == "en"


def test_switch_points_docstring_examples():
    assert switch_points(["zh", "zh", "en", "other", "zh"]) == [2, 4]
    assert switch_points(["ko", "mixed", "ko"]) == [1]


def test_other_tokens_do_not_reset_the_language():
    assert switch_points(["zh", "other", "zh", "other", "en"]) == [4]
    assert switch_points(["other", "en", "en"]) == []


def test_english_after_a_mixed_token_is_a_switch():
    assert switch_points(["ko", "mixed", "en", "ko"]) == [1, 2, 3]


def test_switch_rate():
    assert switch_rate(["zh", "zh", "en", "other", "zh"]) == 0.5  # 2 of 4 language tokens
    assert switch_rate(["other", "other"]) == 0.0


def test_has_switch():
    assert not has_switch(["zh", "zh", "other"])
    assert has_switch(["ko", "mixed"])


def test_math_symbols_inside_latin_unicode_range_are_not_letters():
    assert script_tag("×÷") == "other"
    assert script_tag("café") == "en"
    assert script_tag("中文÷") == "zh"
