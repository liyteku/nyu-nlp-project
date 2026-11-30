"""Tests for csdetect.generation.clean and the pure parts of generate."""

from csdetect.generation.clean import clean_output, reject_reason
from csdetect.generation.generate import assign_generators, request_seed


def test_wrappers_are_stripped_but_the_post_is_not_changed():
    assert clean_output("好的，这是一条帖子：\n今天 meeting 太多了，累死") == "今天 meeting 太多了，累死"
    assert clean_output("“今天 meeting 太多了”") == "今天 meeting 太多了"
    assert clean_output("帖子：今天 meeting 太多了") == "今天 meeting 太多了"
    assert clean_output("今天 meeting 太多了\n\n（注：meeting 指会议）") == "今天 meeting 太多了"
    assert clean_output("<think>想一想</think>\n今天 meeting 太多了") == "今天 meeting 太多了"


def test_refusals_and_empty_replies_give_none():
    assert clean_output("作为一个AI语言模型，我无法完成") is None
    assert clean_output("抱歉，我不能帮你写这个") is None
    assert clean_output("<think>还没想完") is None
    assert clean_output("   ") is None
    assert clean_output(None) is None


def test_quotes_inside_the_post_stay():
    text = "他说“今天 meeting 太多”，我说“那就早点走”"
    assert clean_output(text) == text


def test_reject_reasons_match_the_human_selection():
    ok_cs = "今天的会议特别多，晚上我还得赶一个 deadline，真的好累"
    assert reject_reason(ok_cs, "cs") is None
    assert reject_reason("今天的会议特别多，晚上我还得赶工，真的好累", "cs") == "collapse"
    assert reject_reason("今天买了新的 iPhone，真的好开心啊", "cs") == "collapse"  # a brand only: level 0
    assert reject_reason("今天的会议特别多，晚上我还得赶 deadline", "mono") == "not_mono"
    assert reject_reason("今日の会議は多い、本当に疲れた deadline 啊啊", "cs") == "wrong_script"
    assert reject_reason(ok_cs, "cs", human_text=ok_cs) == "copy"
    assert reject_reason(ok_cs, "cs", target_chars=100) == "length"
    assert reject_reason("1. 今天 meeting 好多 2. 今天 deadline 好多", "cs") == "list"
    assert reject_reason("今天的會議特別多，晚上我還得趕一個 deadline", "cs") == "traditional"
    assert reject_reason("【重磅】今天的会议特别多，晚上我还得赶一个 deadline", "cs") == "title"


def test_generators_get_equal_shares_and_the_same_assignment_each_time():
    originals = [{"id": f"g{i:03d}", "block": "A", "split": "train", "source": "s", "condition": "cs"} for i in range(10)]
    a = assign_generators(originals, ["m1", "m2"], seed=0)
    assert a == assign_generators(originals, ["m1", "m2"], seed=0)
    assert sorted(a.values()).count("m1") == 5
    assert request_seed("x", 1) == request_seed("x", 1) != request_seed("x", 2)


def test_cache_key_is_the_request_hash_and_the_api_key_is_never_stored(tmp_path, monkeypatch):
    import io
    import json
    import urllib.request

    from csdetect.generation.generate import LocalClient

    sent = {}

    class FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(req, timeout=None):
        sent["auth"] = req.headers.get("Authorization")
        body = {"choices": [{"message": {"content": "好的 ok"}, "finish_reason": "stop"}], "usage": {}}
        return FakeResponse(json.dumps(body).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("CSDETECT_LLAMA_KEY", "secret-run-key")
    client = LocalClient({"base_url": "http://127.0.0.1:1/v1"}, cache_dir=tmp_path)
    entry = client.request({"api_model": "m"}, "prompt", seed=1)
    assert sent["auth"] == "Bearer secret-run-key"
    files = list(tmp_path.rglob("*.json"))
    assert len(files) == 1 and entry["key"] == files[0].stem and len(entry["key"]) == 64
    assert "secret-run-key" not in files[0].read_text(encoding="utf-8")
