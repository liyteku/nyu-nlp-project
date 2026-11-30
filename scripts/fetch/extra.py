"""Fetch the extra human corpora that Lewis approved on 29 Nov 2026 (training data for run 2).

All three are older than ChatGPT (30 Nov 2022) and are used only to enlarge the training
pool; the dev and test splits of Blocks A and B do not change.

  simplifyweibo_4_moods  361,744 Sina Weibo posts (same family as weibo_senti_100k; public
                         by 2018). Hugging Face mirror dirtycomputer/simplifyweibo_4_moods.
                         We use the text only.
  lccc                   LCCC-base (Wang et al., 2020): 6.8M cleaned Weibo comment dialogues,
                         MIT. Hugging Face mirror silver/lccc. Human replies to posts.
  ascend                 ASCEND (Lovenia et al., LREC 2022): 12.3K utterances of spontaneous
                         Chinese-English code-switched conversation, CC BY-SA 4.0. Only the
                         transcriptions, through the Hugging Face dataset viewer API (the audio
                         is not downloaded).

    python scripts/fetch/extra.py [--only simplifyweibo_4_moods lccc ascend]

Files are checked against the SHA-256 that Hugging Face lists, downloaded resumably with
scripts/download_models.py's downloader, into data/raw/<source>/ (outside git).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from download_models import download  # noqa: E402  (it also makes ssl use the Windows trust store)

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
UA = {"User-Agent": "csdetect-research/1.0"}
FILES = {
    "simplifyweibo_4_moods": ("dirtycomputer/simplifyweibo_4_moods", ["simplifyweibo_4_moods.csv"]),
    "lccc": ("silver/lccc", ["lccc_base_valid.jsonl.gz", "lccc_base_test.jsonl.gz", "lccc_base_train.jsonl.gz"]),
}


def _json(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return json.load(r)


def fetch_files(source: str) -> None:
    repo, names = FILES[source]
    info = _json(f"https://huggingface.co/api/datasets/{repo}?blobs=true")
    sha = {s["rfilename"]: (s.get("lfs") or {}).get("sha256") for s in info["siblings"]}
    for name in names:
        dest = RAW / source / name
        if dest.exists():
            print(f"  skip {dest.relative_to(RAW)} (already there)")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        download(f"https://huggingface.co/datasets/{repo}/resolve/main/{name}", dest, sha.get(name))
        print(f"  got  {dest.relative_to(RAW)}", flush=True)


def fetch_ascend() -> None:
    dest = RAW / "ascend" / "ascend_transcripts.jsonl"
    if dest.exists():
        print(f"  skip {dest.relative_to(RAW)} (already there)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    keep = ("id", "transcription", "language", "topic", "session_id", "original_speaker_id", "duration")
    rows = []
    for split in ("train", "validation", "test"):
        offset = 0
        while True:
            query = urllib.parse.urlencode({"dataset": "CAiRE/ASCEND", "config": "main", "split": split,
                                            "offset": offset, "length": 100})
            for attempt in range(6):  # the viewer API rate-limits (HTTP 429): back off for minutes
                try:
                    page = _json(f"https://datasets-server.huggingface.co/rows?{query}")
                    break
                except Exception:
                    if attempt == 5:
                        raise
                    time.sleep(30 * (attempt + 1))
            batch = [{**{k: r["row"].get(k) for k in keep}, "split": split} for r in page["rows"]]
            rows += batch
            offset += len(batch)
            if not batch or offset >= page["num_rows_total"]:
                break
            time.sleep(1.5)
        print(f"  ascend {split}: {offset} utterances", flush=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(dest)
    print(f"  got  {dest.relative_to(RAW)} ({len(rows)} utterances)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", default=["simplifyweibo_4_moods", "ascend", "lccc"])
    args = parser.parse_args(argv)
    for source in args.only:
        print(source, flush=True)
        fetch_ascend() if source == "ascend" else fetch_files(source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
