"""The toy sample file must stay valid, and the checker script must run on it."""

import importlib.util
from pathlib import Path

from csdetect.io import read_jsonl
from csdetect.schema import validate_records

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "samples" / "sample.jsonl"


def test_sample_file_is_valid():
    assert validate_records(read_jsonl(SAMPLE), check_groups=True) == []


def test_sample_file_shows_every_block_and_version():
    records = read_jsonl(SAMPLE)
    assert {r["block"] for r in records} == {"A", "B", "C"}
    assert {r["version"] for r in records} == {
        "original", "translation", "control", "topic", "paraphrase", "mono_rewrite",
    }


def test_check_samples_script(capsys):
    spec = importlib.util.spec_from_file_location("check_samples", ROOT / "scripts" / "check_samples.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main([str(SAMPLE)]) == 0
    assert "never switches" in capsys.readouterr().out
