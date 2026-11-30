"""Tests for scripts/extra_corpora.py on tiny synthetic files in the shape of RedNote-Vibe and DMSC v2."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import extra_corpora as ec  # noqa: E402
from csdetect.io import read_jsonl  # noqa: E402
from csdetect.schema import validate_record  # noqa: E402

REPEAT = "这条帖子我们已经有了，不能再用一次哦"


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(ec, "RAW", tmp_path / "raw")
    monkeypatch.setattr(ec, "EXTRA", tmp_path / "extra")
    monkeypatch.setattr(ec, "existing_texts", lambda: {REPEAT})
    (tmp_path / "extra").mkdir()


def test_split_of_is_stable_and_never_trains_held_out_texts():
    assert ec.split_of("x") == ec.split_of("x")
    held = Counter(ec.split_of(f"k{i}", held_out=True) for i in range(2000))
    assert set(held) == {"dev", "test"} and abs(held["dev"] - 1000) < 120
    normal = Counter(ec.split_of(f"k{i}") for i in range(2000))
    assert abs(normal["train"] - 800) < 120 and abs(normal["dev"] - 600) < 120


def test_chunks_join_short_pieces_and_drop_topic_tags():
    note = ("昨天和几个好友去爬山，\n像是回到了学生时代一样兴奋，\n一路上叽叽喳喳说个不停，\n对路边的每一朵野花都要拍照，\n"
            "-\n背包里装满了各种小零食，在山顶找了个平坦的地方坐下。\n#爬山[话题]# #闺蜜[话题]#")
    out = list(ec.chunks(note))
    assert len(ec.normalize(out[0])) >= ec.MIN_CHUNK and "爬山，" in out[0] and "兴奋" in out[0]
    assert all("[话题]" not in c and c != "-" for c in out)
    # The human export separates paragraphs with runs of spaces; a long paragraph is cut into sentences.
    long = "。".join(["今天的天气真的特别好我们一起出去散步了很久"] * 12) + "。"
    pieces = list(ec.chunks("第一段写得比较短  " + long))
    assert len(pieces) >= 3 and all(len(ec.normalize(p)) <= 200 for p in pieces)


def test_rednote_dates_splits_models_and_repeats(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    folder = tmp_path / "raw" / "rednote_vibe"
    folder.mkdir(parents=True)
    human = [
        {"note_id": "a1", "note_title": "t", "local_time": "2021081512", "domain": "美食",
         "desc": "今天去了一家超好吃的brunch店，环境也很chill，服务员小姐姐也特别热情，推荐大家去试试  "
                 "第二段：价格也还可以，人均一百左右，下次还会再来的，带上朋友一起[哭惹R]  "
                 "第三段：最后一段话也挺长的超过十五个字了吧，不过这一段不会被留下来"},
        {"note_id": "a2", "note_title": "t", "local_time": "2022113008",
         "desc": "这是十一月三十日的笔记，日期不早于截止日期，所以不能当作人类文本使用，要被丢掉才对"},
        {"note_id": "a3", "note_title": "t", "local_time": "2020050109", "desc": REPEAT},
    ]
    ai = [{"note_title": "t", "note_content": "这家咖啡店的氛围真的太好了，强烈推荐大家去打卡，拿铁也很好喝，下次还要再来",
           "domain": "美食", "model": "qwen3", "model_family": "qwen"},
          {"note_title": "t", "note_content": "周末和姐妹们一起去爬山，一路上说说笑笑，山顶的风景真的太美了，值得一去",
           "domain": "旅行", "model": "claude-sonnet-4", "model_family": "anthropic"}]
    (folder / "training_set_human.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in human),
                                                     encoding="utf-8")
    (folder / "training_set_aigc.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ai),
                                                    encoding="utf-8")
    ec.cmd_rednote(None)
    h = read_jsonl(tmp_path / "extra" / "rednote_human.jsonl")
    a = read_jsonl(tmp_path / "extra" / "rednote_ai.jsonl")
    assert len(h) == ec.MAX_CHUNKS and all(r["provenance"] == "human" and r["date"] == "2021-08-15" for r in h)
    assert len({r["meta"]["note"] for r in h}) == 1 and len({r["split"] for r in h}) == 1
    assert all(validate_record(r) == [] for r in h + a)
    assert h[0]["condition"] == "cs" and "[" not in h[1]["text"]
    assert all("liked_count" not in r and "note_title" not in r for r in h + a)
    assert [r["generator"] for r in a] == ["qwen3", "claude-sonnet-4"] and all(r["provenance"] == "ai" for r in a)
    assert a[1]["split"] in ("dev", "test")


def test_dmsc_is_evaluation_only_and_keeps_text_and_date(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(ec, "N_DMSC", 2)
    folder = tmp_path / "raw" / "dmsc_v2"
    folder.mkdir(parents=True)
    comments = [("2017-05-01", " 剧情真的很nice，演员演技也在线，值得一看"),
                ("2016-02-03", " 节奏太拖沓了，看到一半就想睡觉，不推荐"),
                ("2015-07-09", " 特效很燃，但是plot太弱了，人物也很单薄"),
                ("2018-01-20", " 配乐一流，画面也很美，看完心情很好"),
                ("2014-03-03", " 一部很普通的电影，没有什么特别的地方"),
                ("2023-01-01", " 这条评论的日期太晚了，不能用的哦"),
                ("2016-08-08", REPEAT)]
    with open(folder / "DMSC.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Movie_Name_EN", "Movie_Name_CN", "Crawl_Date", "Number", "Username", "Date", "Star",
                         "Comment", "Like"])
        for i, (date, text) in enumerate(comments):
            writer.writerow([i, "Movie", "电影", "2017-01-22", i, "someone", date, 3, text, 0])
    ec.cmd_dmsc(None)
    out = read_jsonl(tmp_path / "extra" / "dmsc_human.jsonl")
    assert Counter(r["condition"] for r in out) == {"cs": 2, "mono": 2}
    assert all(r["split"] in ("dev", "test") and r["provenance"] == "human" for r in out)
    assert all("someone" not in json.dumps(r, ensure_ascii=False) for r in out)
    assert {r["date"] for r in out} <= {"2017-05-01", "2016-02-03", "2015-07-09", "2018-01-20", "2014-03-03"}
    assert all(validate_record(r) == [] for r in out)
