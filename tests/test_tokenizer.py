import pytest

from csdetect.data.tokenizer import tokenize


def test_punctuation_is_split_and_repeats_stay_together():
    assert tokenize("Hello, world!!", use_jieba=False) == ["Hello", ",", "world", "!!"]


def test_chinese_is_split_from_english():
    assert tokenize("我今天meeting太多了", use_jieba=False) == ["我", "今", "天", "meeting", "太", "多", "了"]


def test_korean_particle_stays_on_the_english_word():
    assert tokenize("오늘 deadline이라서 너무 바빠ㅠㅠ") == ["오늘", "deadline이라서", "너무", "바빠", "ㅠㅠ"]
    assert tokenize("ㅋㅋㅋ진짜 funny하다") == ["ㅋㅋㅋ", "진짜", "funny하다"]


def test_apostrophes_hyphens_and_numbers():
    text = "don't check-in 3.5 1,000 end."
    assert tokenize(text) == ["don't", "check-in", "3.5", "1,000", "end", "."]


def test_emoji_keep_their_modifiers():
    assert tokenize("好……😂😂 ❤️ 👍🏽", use_jieba=False) == ["好", "……", "😂😂", "❤️", "👍🏽"]


def test_jieba_splits_chinese_into_words():
    pytest.importorskip("jieba")
    assert tokenize("我今天meeting太多了!!") == ["我", "今天", "meeting", "太多", "了", "!!"]
