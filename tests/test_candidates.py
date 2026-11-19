from csdetect.data.candidates import is_candidate
from csdetect.data.normalize import anonymize


def test_chinese_post_with_an_english_word_is_a_candidate():
    assert is_candidate("我今天 meeting 太多了", "zh-en")
    assert not is_candidate("我今天会议太多了", "zh-en")


def test_acronyms_and_two_letter_words_alone_do_not_count():
    assert not is_candidate("今天去看 NBA 比赛了", "zh-en")
    assert not is_candidate("今天感觉还 ok 吧", "zh-en")


def test_post_needs_enough_chinese():
    assert not is_candidate("好 nice", "zh-en")


def test_links_and_mentions_are_ignored():
    assert not is_candidate("真的好看 https://t.cn/abcdef 推荐大家", "zh-en")
    assert not is_candidate("@john_doe 今天天气真好啊", "zh-en")


def test_strict_rule_needs_three_latin_words():
    text = "这个 project 的 idea 和 timeline 都不错"
    assert is_candidate(text, "zh-en", strict=True)
    assert not is_candidate("我今天 meeting 太多了", "zh-en", strict=True)


def test_korean():
    assert is_candidate("오늘 deadline이라서 너무 바빠", "ko-en")
    assert is_candidate("ost도 좋네요", "ko-en")  # a single inserted word still counts as a candidate
    assert not is_candidate("오늘 날씨 진짜 좋다", "ko-en")
    assert not is_candidate("我今天 meeting 太多了", "ko-en")


def test_anonymize():
    assert anonymize("@john 看这个 https://t.co/x 哈哈") == "@USER 看这个 HTTPURL 哈哈"
