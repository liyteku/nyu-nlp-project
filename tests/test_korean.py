"""Block C, Korean-English (csdetect.korean and scripts/ko_*.py)."""

import sys
from pathlib import Path

import pytest

from csdetect.data.tokenizer import tokenize
from csdetect.evaluation.splits import assign_splits
from csdetect.korean import clean, prompts, rule
from csdetect.korean.loaders import load_korean
from csdetect.schema import validate_records

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def level(text):
    return rule.cs_level_ko(tokenize(text, use_jieba=False))


# --------------------------------------------------------------------------- loaders

@pytest.fixture
def raw_dir(tmp_path):
    (tmp_path / "beep").mkdir()
    for i in range(1, 6):
        (tmp_path / "beep" / f"unlabeled_comments_{i}.txt").write_text(
            "오늘 방송 진짜 재밌었다\n\n이번 노래 완전 good이야\n" if i == 1 else "", encoding="utf-8")
    (tmp_path / "nsmc").mkdir()
    (tmp_path / "nsmc" / "ratings.txt").write_text(
        "id\tdocument\tlabel\n8112052\t어릴때보고 지금다시봐도 재밌어요\t1\n9\t\t0\n", encoding="utf-8")
    (tmp_path / "kote").mkdir()
    (tmp_path / "kote" / "train.tsv").write_text("39087\t네 맞습니다 플스는 역시 좋죠\t2,13\n", encoding="utf-8")
    return tmp_path


def test_loaders_read_every_source(raw_dir):
    posts = load_korean(raw_dir)
    assert [p["id"] for p in posts] == ["beep-1-0000001", "beep-1-0000003", "nsmc-8112052", "kote-39087"]
    assert {p["pair"] for p in posts} == {"ko-en"}
    assert all(p["date"] < "2022-11-30" for p in posts)
    assert posts[2]["raw"] == "어릴때보고 지금다시봐도 재밌어요"


# --------------------------------------------------------------------------- the level rule

def test_split_mixed():
    assert rule.split_mixed("deadline이라서") == ("deadline", "이라서")
    assert rule.split_mixed("deadline") is None
    assert rule.split_mixed("영화") is None


@pytest.mark.parametrize("text, expected", [
    ("오늘 진짜 너무 바빠서 힘들다", 0),
    ("이 영화 진짜 boring 했는데 좋았음", 1),
    ("이 영화 진짜 boring 했는데 ending 은 좋았음", 1),   # two single words, not adjacent
    ("오늘 deadline이라서 너무 바빠", 2),                 # English word with a Korean ending
    ("방탄소년단 뷔 thank you so much", 2),               # a phrase
    ("참 sbs 피디는 짝짓기프로 버리질 못하네", 0),         # broadcaster
    ("요즘 jyp자체가 일본으로 눈을 돌림", 0),              # agency with an ending: still a name
    ("sns보니 징징대는스타일인듯", 0),
    ("이번 OST 너무 좋다", 0),                             # all capitals: an acronym
])
def test_level_rule(text, expected):
    assert level(text) == expected


def test_prepare_post_and_filters():
    post = {"id": "nsmc-1", "source": "nsmc", "pair": "ko-en", "date": "2016-06",
            "raw": "이 영화 진짜 boring 했는데 ending 은 좋았음ㅋㅋㅋㅋㅋ"}
    p = rule.prepare_post(post)
    assert p["level"] == 1 and p["reasons"] == [] and p["text"].endswith("ㅋㅋㅋ")
    short = rule.prepare_post({**post, "raw": "좋아요 good"})
    assert "length" in short["reasons"]
    hanja = rule.prepare_post({**post, "raw": "이 영화는 정말 名作 이라고 생각합니다 진짜로"})
    assert "hanja" in hanja["reasons"]
    bot = rule.prepare_post({**post, "raw": "클린봇이 부적절한 표현을 감지한 댓글입니다."})
    assert bot["reasons"] == ["placeholder"]
    about_bot = rule.prepare_post({**post, "raw": "클린봇 틀어주고 뭐냐 ㅋㅋㅋㅋㅋ 기가찬다 정말"})
    assert "placeholder" not in about_bot["reasons"]


def test_human_records_are_valid_and_split_without_train():
    posts = [rule.prepare_post({"id": f"nsmc-{i}", "source": "nsmc", "pair": "ko-en", "date": "2016-06",
                                "raw": f"이 영화 진짜 boring 했는데 좋았음 {i}번째"}) for i in range(9)]
    records = [rule.make_human_record(p, "cs", p["level"]) for p in posts]
    splits = assign_splits(records, seed=0)
    assert set(splits.values()) == {"dev", "test"}
    for r in records:
        r["split"] = splits[r["id"]]
    assert validate_records(records, check_groups=True) == []


# --------------------------------------------------------------------------- outputs

def test_clean_output_strips_wrappers_only():
    assert clean.clean_output_ko("네, 다음은 요청하신 글입니다:\n오늘 meeting이 너무 많았다") == "오늘 meeting이 너무 많았다"
    assert clean.clean_output_ko("글: 오늘 meeting이 너무 많았다\n(참고: 영어 단어 1개)") == "오늘 meeting이 너무 많았다"
    assert clean.clean_output_ko("죄송합니다, 해당 내용은 작성할 수 없습니다.") is None
    assert clean.clean_output_ko(None) is None


@pytest.mark.parametrize("text, condition, reason", [
    ("오늘 meeting이 너무 많아서 진짜 지쳤다 ㅠㅠ", "cs", None),
    ("오늘 회의가 너무 많아서 진짜 지쳤다 ㅠㅠ", "cs", "collapse"),
    ("오늘 회의가 너무 많아서 진짜 지쳤다 ㅠㅠ", "mono", None),
    ("오늘 회의가 너무 많아서 진짜 tired 하다", "mono", "not_mono"),
    ("今天 회의가 너무 많아서 진짜 지쳤다 ㅠㅠ", "mono", "wrong_script"),
    ("", "mono", "empty"),
])
def test_reject_reason(text, condition, reason):
    assert clean.reject_reason_ko(text, condition, target_chars=len(text) or None) == reason


@pytest.mark.parametrize("text, reason", [
    # pilot, 1 December: the model described a comment instead of writing one
    ("재고 목록에 독성 물질이 쌓여 있는데 이를 모르는지 모르겠다는 투로 특정 대상을 비판합니다", "description"),
    ("정부의 언론 통제를 날카롭게 비판합니다.", "description"),
    ("영화의 결말이 아쉽다고 평가하는 리뷰입니다", "description"),
    # human-like comments with the same words are kept
    ("비꼬는 투로 글쓰고 진짜 너무하네요 정말", None),
    ("내가 볼땐 다 미투로 나가리 될 듯 진짜로", None),
    ("이 영화는 영화로 작품으로 평가한다 진짜 최고", None),
])
def test_reject_description(text, reason):
    assert clean.reject_reason_ko(text, "mono") == reason


def test_reject_too_much_english_and_copy():
    text = "오늘 meeting 너무 많고 deadline 도 있고 project 도 review 해야 하고 schedule 도 꽉 차서 바쁘다"
    assert clean.reject_reason_ko(text, "cs", target_english=1) == "too_much_english"  # 5 > 1 + 3
    assert clean.reject_reason_ko(text, "cs", target_english=2) is None
    assert clean.reject_reason_ko(text, "cs", human_text=text) == "copy"


def test_description_check_rejects_english():
    check = clean.check_description_ko("원문", prompts.describe_prompt("").split("\n")[0])
    assert check("영화가 지루했지만 결말은 좋았다는 감상")[2] is None
    assert check("영화가 boring 했다는 감상")[2] == "english_in_description"


def test_write_prompts():
    cs = prompts.write_prompt("cs", "nsmc", "지루한 영화에 대한 불평", 30, 2)
    assert "네이버 영화 리뷰" in cs and "30자" in cs and "2개" in cs and "알파벳" in cs
    mono = prompts.write_prompt("mono", "beep", "지루한 영화에 대한 불평", 30)
    assert "한국어로만" in mono and "{" not in mono


# --------------------------------------------------------------------------- scripts

def test_generation_assignment_is_balanced():
    import ko_generate

    originals = [{"id": f"nsmc-{i}", "source": "nsmc", "condition": "cs", "split": "dev",
                  "meta": {"ko_set": "dev"}} for i in range(10)]
    counts = {}
    for g in ko_generate.assignment(originals).values():
        counts[g] = counts.get(g, 0) + 1
    assert sorted(counts.values()) == [5, 5]


def test_evaluate_on_toy_scores():
    import ko_evaluate

    dev = []
    for i in range(20):
        for prov, cond in (("human", "cs"), ("ai", "cs"), ("human", "mono"), ("ai", "mono")):
            dev.append({"id": f"{prov}-{cond}-{i}", "group_id": f"g{cond}{i}", "provenance": prov, "condition": cond,
                        "meta": {"model": "m"} if prov == "ai" else {}})
    scores = {r["id"]: (1.0 if r["provenance"] == "ai" else 0.0) + 0.01 * int(r["id"].rsplit("-", 1)[1]) for r in dev}
    row = ko_evaluate.evaluate("toy", scores, dev, dev, n_boot=50)
    assert row["auroc_cs"] == 1.0 and row["auroc_mono"] == 1.0
    assert row["ai_caught_cs"] == 1.0 and row["human_flagged_mono"] <= 0.05


def test_evaluate_groups_and_pairs():
    """A detector that flags every code-switched human comment and no Korean-only one."""
    import ko_evaluate

    recs = []
    for i in range(40):
        recs.append({"id": f"cs{i}", "group_id": f"cs{i}", "provenance": "human", "condition": "cs",
                     "meta": {"ko_group": "verified_cs"}, "text": "x"})
        recs.append({"id": f"mo{i}", "group_id": f"mo{i}", "provenance": "human", "condition": "mono",
                     "meta": {"ko_group": "matched_mono", "matched_to": f"cs{i}"}, "text": "x"})
        recs.append({"id": f"la{i}", "group_id": f"la{i}", "provenance": "human", "condition": "mono",
                     "meta": {"ko_group": "latin_control"}, "text": "x"})
        recs.append({"id": f"ai{i}", "group_id": f"cs{i}", "provenance": "ai", "condition": "cs",
                     "meta": {"model": "m"}, "text": "x"})
    scores = {r["id"]: {"cs": 0.9, "mo": 0.01 * int(r["id"][2:]), "la": 0.0, "ai": 1.0}[r["id"][:2]] for r in recs}
    row = ko_evaluate.evaluate("toy", scores, recs, recs, n_boot=50)
    assert row["human_flagged_cs"] == 1.0 and row["human_flagged_latin"] == 0.0
    assert row["human_flagged_mono"] <= 0.05
    assert row["paired_flags"]["n"] == 40 and row["paired_flags"]["p_value"] < 0.001
    assert ko_evaluate.formality("정말 감사합니다. 좋은 하루 되세요") > ko_evaluate.formality("진짜 고마워 ㅋㅋ 좋은 하루")
