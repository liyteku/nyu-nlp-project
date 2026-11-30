"""Download the detector and scoring models and the held-out generator, resumably.

    python scripts/download_models.py            # everything that is missing, in order
    python scripts/download_models.py --list     # what is there and what is missing

Our connection is slow (about 1 MB/s), so each file is fetched in 4 parallel
ranged streams into <file>.p0 ... <file>.p3, which are joined and checked
against the SHA-256 that Hugging Face lists. Stopping is safe: run the script
again and it continues where the part files end. Keep --streams the same
between runs (the part boundaries depend on it).

Hugging Face models go to models/hf/<repo>/ (git-ignored); the held-out GGUF
goes to LM Studio's model folder so that LM Studio can load it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

try:  # verify certificates with the Windows trust store: GitHub's download host sends an
    import truststore  # incomplete chain that OpenSSL alone cannot complete

    truststore.inject_into_ssl()
except ImportError:
    pass

REPO_ROOT = Path(__file__).resolve().parents[1]
HF_DIR = REPO_ROOT / "models" / "hf"
LMS_DIR = Path.home() / ".lmstudio" / "models"
USER_AGENT = "csdetect-research-fetch/0.1"

HF_REPOS_FIRST = [
    "Hello-SimpleAI/chatgpt-detector-roberta-chinese",
    "yuchuantian/AIGC_detector_zhv3short",
    "desklib/ai-text-detector-v1.01",
    "baidu/ERNIE-4.5-0.3B-Base-PT",
    "baidu/ERNIE-4.5-0.3B-PT",
]
# Generator files, fetched before the Qwen scoring models (generation comes first). Hunyuan-4B
# was tried and rejected in the pilot (it rarely code-switched); InternLM3-8B is the second
# main generator (configs/generation.json).
GGUF = [("bartowski/tencent_Hunyuan-4B-Instruct-GGUF", "tencent_Hunyuan-4B-Instruct-Q4_K_M.gguf"),
        ("lmstudio-community/internlm3-8b-instruct-GGUF", "internlm3-8b-instruct-Q4_K_M.gguf")]
HF_REPOS_LAST = [
    "Qwen/Qwen2.5-1.5B",
    "Qwen/Qwen2.5-1.5B-Instruct",
]
HF_REPOS = HF_REPOS_FIRST + HF_REPOS_LAST
SKIP_SUFFIXES = (".md", ".gitattributes", ".png", ".jpg")


def _get(url: str, headers: dict | None = None, timeout: int = 60):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def _size(url: str) -> int:
    with _get(url, {"Range": "bytes=0-0"}) as r:
        return int(r.headers["Content-Range"].split("/")[-1])


def _fetch_part(url: str, start: int, end: int, path: Path, counter: list) -> None:
    done = path.stat().st_size if path.exists() else 0
    while start + done <= end:
        try:
            with _get(url, {"Range": f"bytes={start + done}-{end}"}) as r, open(path, "ab") as f:
                while chunk := r.read(1 << 16):
                    f.write(chunk)
                    done += len(chunk)
                    counter[0] += len(chunk)
        except Exception as err:  # network hiccup: wait and continue from the file's end
            print(f"  retry {path.name}: {err}", flush=True)
            time.sleep(5)
            done = path.stat().st_size if path.exists() else 0


def download(url: str, dest: Path, sha256: str | None, streams: int = 4) -> None:
    """Fetch ``url`` to ``dest`` in parallel ranges, resuming part files; check the hash."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = _size(url)
    step = -(-size // streams)
    parts = [(i * step, min(size, (i + 1) * step) - 1, Path(f"{dest}.p{i}")) for i in range(streams)]
    counter = [sum(p.stat().st_size for _, _, p in parts if p.exists())]
    print(f"get {dest.relative_to(dest.parents[2])} ({size / 1e9:.2f} GB, {counter[0] / 1e9:.2f} GB already)", flush=True)
    threads = [threading.Thread(target=_fetch_part, args=(url, s, e, p, counter), daemon=True) for s, e, p in parts if s <= e]
    for t in threads:
        t.start()
    last, last_t = counter[0], time.time()
    while any(t.is_alive() for t in threads):
        time.sleep(1)
        if time.time() - last_t >= 30:
            print(f"  {counter[0] / 1e9:.2f}/{size / 1e9:.2f} GB  {(counter[0] - last) / (time.time() - last_t) / 1e6:.2f} MB/s",
                  flush=True)
            last, last_t = counter[0], time.time()
    h = hashlib.sha256()
    tmp = dest.with_name(dest.name + ".tmp")
    with open(tmp, "wb") as out:
        for _, _, p in parts:
            if p.exists():
                with open(p, "rb") as f:
                    while chunk := f.read(1 << 20):
                        out.write(chunk)
                        h.update(chunk)
    if tmp.stat().st_size != size or (sha256 and h.hexdigest() != sha256):
        tmp.unlink()
        raise SystemExit(f"{dest.name}: size or SHA-256 does not match; delete its part files and run again")
    os.replace(tmp, dest)
    for _, _, p in parts:
        p.unlink(missing_ok=True)


def repo_files(repo: str) -> list[dict]:
    with _get(f"https://huggingface.co/api/models/{repo}/tree/main") as r:
        return [f for f in json.load(r) if f.get("type") == "file" and not f["path"].endswith(SKIP_SUFFIXES)]


def plan() -> list[tuple[str, Path, str | None]]:
    def hf(repos):
        return [(f"https://huggingface.co/{repo}/resolve/main/{f['path']}", HF_DIR / repo / f["path"],
                 (f.get("lfs") or {}).get("oid")) for repo in repos for f in repo_files(repo)]

    jobs = hf(HF_REPOS_FIRST)
    for repo, name in GGUF:
        f = next(x for x in repo_files(repo) if x["path"] == name)
        jobs.append((f"https://huggingface.co/{repo}/resolve/main/{name}", LMS_DIR / repo / name,
                     (f.get("lfs") or {}).get("oid")))
    return jobs + hf(HF_REPOS_LAST)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--streams", type=int, default=4)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)
    jobs = plan()
    if args.list:
        for _, dest, _ in jobs:
            partial = sum(Path(f"{dest}.p{i}").stat().st_size for i in range(args.streams) if Path(f"{dest}.p{i}").exists())
            state = "done" if dest.exists() else (f"partial {partial / 1e6:.0f} MB" if partial else "missing")
            print(f"{state:>16}  {dest}")
        return 0
    for url, dest, sha in jobs:
        download(url, dest, sha, streams=args.streams)
    print("all downloads complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
