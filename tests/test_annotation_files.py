"""Tests for scripts/annotation_files.py on synthetic records: sampling rules, the Excel
workbooks, the conversion of old text tables, and scoring."""

import csv
import json
import sys
from pathlib import Path

import pytest
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import annotation_files as af  # noqa: E402
from csdetect.io import read_table, write_xlsx  # noqa: E402


def _record(rid, group, provenance, model=None):
    tokens = ["今天", "meeting", "太", "多", "了"]
    r = {"id": rid, "group_id": group, "provenance": provenance, "condition": "cs",
         "version": "original" if provenance == "human" else "topic", "text": "今天meeting太多了", "tokens": tokens}
    if model:
        r["meta"] = {"model": model}
    return r


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    processed.mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "generation.json").write_text(json.dumps({"generators": ["g1", "g2"]}))
    human = [_record(f"weibo-{i:04d}", f"weibo-{i:04d}", "human") for i in range(330)]
    ai = [_record(f"weibo-{i:04d}.topic.{'g1' if i % 2 else 'g2'}", f"weibo-{i:04d}", "ai", "g1" if i % 2 else "g2")
          for i in range(300)]
    for name, rows in (("block_a_dev.jsonl", human), ("ai_block_a_dev.jsonl", ai)):
        (processed / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(af, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(af, "PROCESSED", processed)
    monkeypatch.setattr(af, "ANNOTATION", tmp_path / "annotation")
    monkeypatch.setattr(af, "TABLES", tmp_path / "tables")
    return tmp_path


def test_make_follows_the_sampling_rules(workspace):
    af.make(["x", "y"])
    rows = read_table(workspace / "annotation" / "blind_x.xlsx")
    key = json.loads((workspace / "annotation" / "blind_key.json").read_text())
    assert len(rows) == 200 and [r["item"] for r in rows] == list(key)
    ids = list(key.values())
    groups = [i.split(".")[0] for i in ids]
    assert len(set(groups)) == 200                       # 200 different groups
    assert sum(i.endswith(".g1") for i in ids) == 50 and sum(i.endswith(".g2") for i in ids) == 50
    assert all("weibo" not in v for r in rows for v in r.values())  # no record id reaches the annotator
    assert read_table(workspace / "annotation" / "blind_y.xlsx") == rows
    tag_key = json.loads((workspace / "annotation" / "tags_key.json").read_text())
    assert len(tag_key) == 100 and not set(tag_key.values()) & set(ids)
    tag_rows = read_table(workspace / "annotation" / "tags_x.xlsx")
    assert {r["token"] for r in tag_rows} == {"meeting"}
    assert tag_rows[0]["context"] == "今天【meeting】太多了"
    with pytest.raises(SystemExit):
        af.make(["x"])                                    # never overwrites


def test_workbook_has_drop_downs_and_instructions(workspace):
    af.make(["x"])
    workbook = load_workbook(workspace / "annotation" / "blind_x.xlsx")
    sheet = workbook["annotate"]
    lists = {str(dv.sqref): dv.formula1 for dv in sheet.data_validations.dataValidation}
    assert lists == {"C2:C201": '"H,A"', "D2:D201": '"1,2,3"', "E2:E201": '"x"'}
    assert sheet.freeze_panes == "B2" and sheet["B2"].alignment.wrap_text
    assert workbook.sheetnames == ["annotate", "instructions"]


def _fill_blind(path, key, guess):
    rows = read_table(path)
    for r in rows:
        r["guess"], r["natural"] = guess(key[r["item"]]), "3"
    write_xlsx(path, rows=rows, **af.SHEETS["blind"])


def test_score_counts_guesses_and_agreement(workspace):
    af.make(["x", "y"])
    key = json.loads((workspace / "annotation" / "blind_key.json").read_text())
    _fill_blind(workspace / "annotation" / "blind_x.xlsx", key, lambda i: "A" if "." in i else "H")
    _fill_blind(workspace / "annotation" / "blind_y.xlsx", key, lambda i: "H")
    af.score(["x", "y"])
    result = json.loads((workspace / "tables" / "annotation_blind.json").read_text())
    assert result["annotators"]["x"]["accuracy"] == 1.0
    assert result["annotators"]["y"]["accuracy"] == 0.5 and result["annotators"]["y"]["ai_taken_for_human"] == 1.0
    assert result["agreement"]["guess"]["agreement"] == 0.5 and result["agreement"]["guess"]["n"] == 200
    assert result["annotators"]["x"]["mean_naturalness"] == {"g1": 3.0, "g2": 3.0, "human": 3.0}


def test_to_xlsx_keeps_answers_already_typed(workspace):
    annotation = workspace / "annotation"
    annotation.mkdir()
    old = annotation / "blind_x.tsv"
    with open(old, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=af.BLIND_COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerow({"item": "b001", "text": "今天meeting太多了", "guess": "H", "natural": "2", "seen": ""})
        writer.writerow({"item": "b002", "text": "好的ok", "guess": "", "natural": "", "seen": ""})
    af.to_xlsx(["x"])
    assert not old.exists() and (annotation / "blind_x.tsv.bak").exists()
    rows = read_table(annotation / "blind_x.xlsx")
    assert rows[0] == {"item": "b001", "text": "今天meeting太多了", "guess": "H", "natural": "2", "seen": ""}
    assert rows[1]["guess"] == "" and len(rows) == 2
