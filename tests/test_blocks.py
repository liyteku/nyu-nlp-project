"""Tests for the human-side block building and the level rule."""

import pytest

from csdetect.data.blocks import calvillo_triples, cap_sources, length_matched_sample, make_human_record
from csdetect.data.candidates import cs_level, english_word_indices, is_mostly_english
from csdetect.data.filters import format_reasons, looks_traditional
from csdetect.data.loaders import desegment
from csdetect.data.tokenizer import tokenize
from csdetect.schema import validate_records


def level(text):
    return cs_level(tokenize(text))


@pytest.mark.parametrize("text, expected", [
    ("我今天 meeting 太多了", 1),
    ("房间还在，still available", 2),
    ("这个 project 的 idea 和 timeline 都不错", 2),
    ("今天去看 NBA 了", 0),            # acronym
    ("iPhone 又涨价了", 0),            # brand
    ("我在China_irl看到的", 0),        # place and subreddit
    ("好开心haha", 0),                 # laughter
    ("mark一下，回头再看", 1),
    ("Happy New Year！今年也要加油", 2),
    ("我还记得当年Tucker和Jon Stewart在Crossfire上对话", 0),  # names
    ("清迈的Mango Tango，专门吃芒果的地方", 0),               # a shop name
    ("很可能是isp的问题", 0),                                 # rare short string
    ("明天10am见", 0),
    ("United States 是个好地方", 0),
])
def test_level_rule(text, expected):
    assert level(text) == expected


def test_mostly_english():
    assert is_mostly_english(tokenize("Trump said China is bad 哈哈"))
    assert not is_mostly_english(tokenize("我今天 meeting 太多了"))


def test_english_word_indices_point_at_the_words():
    tokens = tokenize("我今天 meeting 太多了，晚上还要赶 deadline")
    assert [tokens[i] for i in english_word_indices(tokens)] == ["meeting", "deadline"]


def test_format_filters():
    assert "title" in format_reasons("【十二星座】好准", "【十二星座】好准")
    assert "inline_hashtag" in format_reasons("今天看了#某节目#太好看了", "今天看了太好看了")
    assert "share" in format_reasons("（图via网络）好看", "（图via网络）好看")
    assert "promo" in format_reasons("两双还包邮尽情下单吧", "两双还包邮尽情下单吧")
    assert "garbled" in format_reasons("九?年???，人爆多", "九?年???，人爆多")
    assert looks_traditional("這是一個測試，我們都很開心")
    assert not looks_traditional("这是一个测试，我们都很开心")


def test_desegment():
    assert desegment("apartment 有 停车场 ， parking is free ；") == "apartment有停车场，parking is free；"


def post(i, source, raw, n_chars=None):
    p = {"id": f"{source}-{i:03d}", "source": source, "pair": "zh-en", "date": "2019-01", "raw": raw,
         "text": raw, "n_chars": len(raw) if n_chars is None else n_chars}
    return p


def test_length_matching_and_source_caps():
    cs = [make_human_record(post(i, "s1", "我今天 meeting 太多了" + "啊" * i), "A", "cs", cs_level=1) for i in range(5)]
    mono = [post(100 + i, "s1", "我" * n) for i, n in enumerate([5, 15, 16, 17, 18, 19, 30, 40])]
    chosen = length_matched_sample(cs, mono, seed=1)
    assert len(chosen) == 5 and len({p["id"] for p in chosen}) == 5
    assert sorted(p["n_chars"] for p in chosen) == [15, 16, 17, 18, 19]  # exact lengths when available
    mixed = [{"source": "a", "i": i} for i in range(10)] + [{"source": "b", "i": i} for i in range(4)]
    capped = cap_sources(mixed, max_share=0.5, seed=0)
    assert sum(1 for r in capped if r["source"] == "a") == 4 and len(capped) == 8


def test_calvillo_triples_are_valid_groups():
    posts = [
        {"id": "calvillo-CMU_2", "source": "calvillo2020", "pair": "zh-en", "date": "2018-11",
         "raw": "lease从八月开始，具体日期可以商量。", "translation": "租约从八月开始，具体日期可以商量。",
         "control": "房子的照片在附件中。", "control_key": "CMU_296"},
        {"id": "calvillo-CMU_3", "source": "calvillo2020", "pair": "zh-en", "date": "2018-11",
         "raw": "请联系em@26 email", "translation": "请联系em@26", "control": "房子共有三个厕所。",
         "control_key": "CMU_297"},
    ]
    records = calvillo_triples(posts)
    assert [r["version"] for r in records] == ["original", "translation", "control"]  # CMU_3 has Latin in its translation
    assert all(r["group_id"] == "calvillo-CMU_2" for r in records)
    assert validate_records(records, check_groups=True) == []
