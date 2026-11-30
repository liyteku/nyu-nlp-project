import pytest

from csdetect.io import find_table, read_jsonl, read_table, write_jsonl
from csdetect.schema import detector_input, validate_record, validate_records

HUMAN = {
    "id": "toy-001",
    "group_id": "toy-001",
    "block": "A",
    "pair": "ko-en",
    "source": "toy",
    "provenance": "human",
    "condition": "cs",
    "version": "original",
    "date": "2020-01-01",
    "text": "오늘 deadline이라서 너무 바빠",
    "tokens": ["오늘", "deadline이라서", "너무", "바빠"],
    "lang_tags": ["ko", "mixed", "ko", "ko"],
}
AI = {
    "id": "toy-001.topic.example",
    "group_id": "toy-001",
    "block": "A",
    "pair": "ko-en",
    "source": "toy",
    "provenance": "ai",
    "condition": "cs",
    "version": "topic",
    "date": "2026-11-18",
    "generator": "example-llm",
    "text": "오늘 deadline 때문에 정말 바빠요",
}


def problems_of(base, **changes):
    return validate_record(dict(base, **changes))


def test_jsonl_round_trip(tmp_path):
    path = tmp_path / "new_folder" / "records.jsonl"
    assert write_jsonl([HUMAN, AI], path) == 2
    assert read_jsonl(path) == [HUMAN, AI]
    assert "deadline이라서" in path.read_text(encoding="utf-8")  # not escaped as \uXXXX


def test_read_jsonl_names_the_bad_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id": "a"}\n\n{not json}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 3"):
        read_jsonl(path)


def test_valid_records_pass():
    assert validate_records([HUMAN, AI], check_groups=True) == []


def test_detector_input_hides_the_answer():
    assert detector_input(HUMAN) == {
        "text": HUMAN["text"], "tokens": HUMAN["tokens"], "pair": "ko-en",
    }
    assert set(detector_input(AI)) == {"text", "pair"}  # no id, provenance, generator, version or date


def test_generator_goes_with_ai_only():
    without = {k: v for k, v in AI.items() if k != "generator"}
    assert any("generator" in p for p in validate_record(without))
    assert any("generator" in p for p in problems_of(HUMAN, generator="x"))


def test_version_must_fit_provenance():
    assert any("version" in p for p in problems_of(HUMAN, version="topic"))
    assert any("version" in p for p in problems_of(AI, version="original"))


def test_only_the_original_post_is_its_own_group():
    assert any("group_id" in p for p in problems_of(HUMAN, group_id="other"))
    assert any("group_id" in p for p in problems_of(AI, group_id=AI["id"]))


def test_human_text_must_be_older_than_chatgpt():
    for ok in ("2022-11-29", "2022-10", "2014"):
        assert problems_of(HUMAN, date=ok) == []
    for bad in ("2022-11-30", "2022-11", "2022", "2024-05-01"):
        assert any("before 2022-11-30" in p for p in problems_of(HUMAN, date=bad))
    assert any("YYYY" in p for p in problems_of(HUMAN, date="11/2020"))
    no_date = {k: v for k, v in HUMAN.items() if k != "date"}
    assert any("date" in p for p in validate_record(no_date))


def test_translations_and_rewrites_are_monolingual():
    for base, version in ((HUMAN, "translation"), (HUMAN, "control"), (AI, "mono_rewrite")):
        changed = dict(base, id=base["id"] + ".x", version=version)
        assert any("mono" in p for p in validate_record(changed))
        assert validate_record(dict(changed, condition="mono")) == []


def test_cs_level_must_fit_condition():
    assert problems_of(HUMAN, cs_level=2) == []
    assert problems_of(HUMAN, cs_level=0) != []
    assert problems_of(HUMAN, cs_level=1, condition="mono") != []
    assert problems_of(HUMAN, cs_level=True) != []


def test_split_values():
    assert problems_of(HUMAN, split="dev") == []
    assert any("split" in p for p in problems_of(HUMAN, split="val"))
    assert any("no training part" in p for p in problems_of(HUMAN, block="C", split="train"))


def test_language_tags_must_match_tokens():
    assert any("one tag per token" in p for p in problems_of(HUMAN, lang_tags=["ko"]))
    bad_tags = ["ko", "lang2", "ko", "ko"]
    assert any("unknown language tags" in p for p in problems_of(HUMAN, lang_tags=bad_tags))


def test_unknown_fields_and_bad_values_are_reported():
    assert any("unknown fields" in p for p in problems_of(HUMAN, label="human"))
    assert any("'pair'" in p for p in problems_of(HUMAN, pair="ja-en"))
    assert any("'provenance'" in p for p in problems_of(HUMAN, provenance="bot"))
    assert any("'meta'" in p for p in problems_of(HUMAN, meta="note"))
    assert problems_of(HUMAN, meta={"note": "x"}, text_raw="@USER 오늘 deadline이라서 너무 바빠") == []


def test_duplicate_ids_and_missing_groups():
    orphan = dict(AI, id="x.topic.example", group_id="missing")
    problems = validate_records([HUMAN, AI, orphan, HUMAN], check_groups=True)
    assert "toy-001: duplicate id" in problems
    assert any(p.startswith("x.topic.example: group_id 'missing'") for p in problems)
    assert validate_records([orphan]) == []  # groups are only checked when asked


def test_a_group_stays_together():
    human = dict(HUMAN, split="train")
    assert validate_records([human, dict(AI, split="train")], check_groups=True) == []
    problems = validate_records([human, dict(AI, split="test")], check_groups=True)
    assert any("'split' differs" in p for p in problems)
    problems = validate_records([HUMAN, dict(AI, block="B")], check_groups=True)
    assert any("'block' differs" in p for p in problems)


def test_ai_version_of_a_post_keeps_its_condition():
    problems = validate_records([HUMAN, dict(AI, condition="mono")], check_groups=True)
    assert any("same 'condition'" in p for p in problems)


# Tables filled in by annotators: every way Excel, WPS or an editor may save them.

TABLE_ROWS = [{"item": "b001", "text": "今天meeting太多了", "guess": "H"}, {"item": "b002", "text": "好, ok", "guess": ""}]


def _table_text(delimiter):
    lines = [delimiter.join(TABLE_ROWS[0])]
    for row in TABLE_ROWS:
        cells = [f'"{v}"' if delimiter in v else v for v in row.values()]
        lines.append(delimiter.join(cells))
    return "\r\n".join(lines) + "\r\n"


@pytest.mark.parametrize("encoding,delimiter", [
    ("utf-8-sig", "\t"),   # as we write it
    ("utf-8", "\t"),       # a text editor without a byte-order mark
    ("utf-16", "\t"),      # Excel: "Unicode Text"
    ("gb18030", "\t"),     # Excel or WPS: "Text (Tab delimited)" on Chinese Windows
    ("utf-8-sig", ","),    # Excel: "CSV UTF-8"
])
def test_read_table_accepts_what_spreadsheets_save(tmp_path, encoding, delimiter):
    path = tmp_path / "blind_x.tsv"
    path.write_bytes(_table_text(delimiter).encode(encoding))
    assert read_table(path) == TABLE_ROWS


def test_find_table_falls_back_to_other_suffixes(tmp_path):
    (tmp_path / "blind_x.txt").write_text("item\n", encoding="utf-8")
    assert find_table(tmp_path / "blind_x.tsv") == tmp_path / "blind_x.txt"
    with pytest.raises(FileNotFoundError):
        find_table(tmp_path / "tags_x.tsv")
