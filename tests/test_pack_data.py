"""The team data package (scripts/pack_data.py): paths from the repository root, hashes, skipped files."""

import hashlib
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pack_data as P  # noqa: E402


def test_pack_keeps_repo_paths_and_hashes(tmp_path, monkeypatch):
    (tmp_path / "data" / "processed" / "v2").mkdir(parents=True)
    (tmp_path / "data" / "processed" / "v2" / "records.jsonl").write_text('{"id": "a"}\n', encoding="utf-8")
    (tmp_path / "data" / "processed" / "notes.bak").write_text("old", encoding="utf-8")
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "x.jsonl.gz").write_bytes(b"\x1f\x8b fake gzip")
    monkeypatch.setattr(P, "REPO_ROOT", tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    zip_path, manifest = P.pack("core", ["data/processed", "data/raw/x.jsonl.gz"], out, "2026-11-30")
    names = [a for a, _, _ in manifest]
    assert names == ["data/processed/v2/records.jsonl", "data/raw/x.jsonl.gz"]  # .bak skipped
    with zipfile.ZipFile(zip_path) as zf:
        assert zf.namelist() == names and zf.testzip() is None
        assert zf.getinfo("data/raw/x.jsonl.gz").compress_type == zipfile.ZIP_STORED
        data = zf.read("data/processed/v2/records.jsonl")
    assert manifest[0][2] == hashlib.sha256(data).hexdigest()
