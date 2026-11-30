"""The extra pool of run 2 (29 Nov; corpora approved by Lewis): more training posts, and human
comments for Q4. Training and development only: the dev and test splits of Blocks A and B do
not change, and no extra text repeats a text already in our data.

    python scripts/extra_pool.py build        # human posts from simplifyweibo_4_moods, once
    python scripts/extra_pool.py generate     # DeepSeek describes and writes for them, as for Block A
    python scripts/extra_pool.py comments     # human replies to Weibo posts from LCCC-base
    python scripts/extra_pool.py comments-test  # as many from LCCC's test file, for the final run
    python scripts/extra_pool.py human-cs     # the other code-switched posts, human only (balance)

build: every post of simplifyweibo_4_moods (data/raw/simplifyweibo_4_moods/) goes through the
same normalize, level rule and filters as Block A (csdetect.data.blocks.prepare_post). Posts
that repeat a text of weibo_senti_100k, Reddit or Block B are dropped. Up to N_CS code-switched
posts and as many length-matched Chinese-only posts are kept, as split "train" records in
data/processed/extra/block_a_extra.jsonl (outside the frozen data/processed/*.jsonl).

comments: LCCC splits its text into characters, and splits English words into letters, so only
replies without Latin letters are used (their spaces removed): human Chinese-only comments,
with the post they answer, in data/processed/extra/lccc_comments.jsonl.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import json
import os
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from csdetect.data.blocks import length_matched_sample, make_human_record, prepare_post  # noqa: E402
from csdetect.generation import generate as gen  # noqa: E402
from csdetect.io import read_jsonl, write_jsonl  # noqa: E402

RAW = REPO_ROOT / "data" / "raw"
EXTRA = REPO_ROOT / "data" / "processed" / "extra"
OUT = gen.GENERATION_DIR / "extra"
N_CS = 3000
N_COMMENTS = 1500
SEED = 2029


def existing_texts() -> set[str]:
    from csdetect.data.prepared import load_prepared

    texts = {p["text"] for p in load_prepared(verbose=False)}
    for split in ("dev", "test"):
        texts |= {r["text"] for r in read_jsonl(REPO_ROOT / "data" / "processed" / f"block_b_{split}.jsonl")}
    return texts


def cmd_build(args) -> None:
    path = EXTRA / "block_a_extra.jsonl"
    if path.exists():
        raise SystemExit(f"{path} exists: the extra posts are chosen once")
    posts = []
    with open(RAW / "simplifyweibo_4_moods" / "simplifyweibo_4_moods.csv", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        next(reader)
        for i, row in enumerate(reader):  # the emotion label (row[0]) is not used
            posts.append({"id": f"sweibo-{i:06d}", "source": "simplifyweibo_4_moods", "pair": "zh-en",
                          "date": "2018-01", "raw": row[1]})
    print(f"{len(posts):,} posts; preparing (normalize, tokens, level, filters)...", flush=True)
    prepared = [prepare_post(p) for p in posts]
    seen = existing_texts()
    eligible, repeats = [], 0
    for p in prepared:
        if p["reasons"]:
            continue
        if p["text"] in seen:
            repeats += 1
            continue
        seen.add(p["text"])
        eligible.append(p)
    cs = [p for p in eligible if p["level"] >= 1]
    mono = [p for p in eligible if not p["has_latin"]]
    rng = random.Random(SEED)
    chosen = rng.sample(cs, min(N_CS, len(cs)))
    cs_records = [make_human_record(p, "A", "cs", cs_level=p["level"]) for p in sorted(chosen, key=lambda p: p["id"])]
    mono_records = [make_human_record(p, "A", "mono")
                    for p in sorted(length_matched_sample(cs_records, mono, seed=SEED), key=lambda p: p["id"])]
    records = [dict(r, split="train") for r in cs_records + mono_records]
    write_jsonl(records, path)
    summary = {"posts": len(posts), "eligible": len(eligible), "repeats_of_our_data": repeats,
               "cs_eligible": len(cs), "mono_eligible": len(mono), "cs": len(cs_records), "mono": len(mono_records)}
    (EXTRA / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def cmd_human_cs(args) -> None:
    """Every other usable code-switched post of simplifyweibo_4_moods, as human-only training posts
    (no AI counterpart), to balance English between the classes: data/processed/extra/human_cs_rest.jsonl."""
    path = EXTRA / "human_cs_rest.jsonl"
    if path.exists():
        raise SystemExit(f"{path} exists")
    chosen = {r["id"] for r in read_jsonl(EXTRA / "block_a_extra.jsonl")}
    posts = []
    with open(RAW / "simplifyweibo_4_moods" / "simplifyweibo_4_moods.csv", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        next(reader)
        for i, row in enumerate(reader):
            posts.append({"id": f"sweibo-{i:06d}", "source": "simplifyweibo_4_moods", "pair": "zh-en",
                          "date": "2018-01", "raw": row[1]})
    seen = existing_texts() | {r["text"] for r in read_jsonl(EXTRA / "block_a_extra.jsonl")}
    records = []
    for post in posts:
        if post["id"] in chosen:
            continue
        p = prepare_post(post)
        if p["reasons"] or p["level"] < 1 or p["text"] in seen:
            continue
        seen.add(p["text"])
        records.append(dict(make_human_record(p, "A", "cs", cs_level=p["level"]), split="train"))
    write_jsonl(records, path)
    print(f"{len(records)} more human code-switched posts -> {path}")


def cmd_generate(args) -> None:
    groups = read_jsonl(EXTRA / "block_a_extra.jsonl")
    config = gen.load_config()
    name = config["generators"][0]
    gen.PLATFORM.setdefault("simplifyweibo_4_moods", "微博")
    os.environ.pop("CSDETECT_LLAMA_KEY", None)
    client = gen.LocalClient(config["api"])
    workers = config["api"].get("workers", 8)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    log = gen.Log(gen.GENERATION_DIR / "logs" / f"{stamp}_extra_{name}.jsonl")
    described = gen.describe(groups, client, config, log, workers=workers)
    written = gen.write(groups, described, {r["id"]: name for r in groups}, name, client, config, log, workers=workers)
    records = []
    for r in groups:
        out = written.get(r["id"])
        if not out:
            continue
        key = out["cache_key"]
        entry = json.loads((gen.GENERATION_DIR / "cache" / key[:2] / f"{key}.json").read_text(encoding="utf-8"))
        records.append(gen.ai_record(r, "topic", out, name, config, described[r["id"]], "write", entry["time_utc"][:10]))
    write_jsonl(records, EXTRA / "ai_block_a_extra.jsonl")
    print(json.dumps(gen.summarize_log(log.path), indent=2, ensure_ascii=False))
    print(f"{len(records)} AI posts for {len(groups)} human posts -> {EXTRA / 'ai_block_a_extra.jsonl'}")


def cmd_comments(args) -> None:
    _comments("lccc_base_valid.jsonl.gz", EXTRA / "lccc_comments.jsonl", "lccc", existing_texts())


def cmd_comments_test(args) -> None:
    """As many human replies from LCCC-base's test file, for the final run's comment checks (the
    dev checks use the valid file's): data/processed/extra/lccc_comments_test.jsonl. None repeats
    a text of the dev replies or of the comment pool (scripts/comment_pool.py)."""
    seen = existing_texts()
    for name in ("lccc_comments.jsonl", "comments_train.jsonl"):
        if (EXTRA / name).exists():
            seen |= {r["text"] for r in read_jsonl(EXTRA / name)}
    _comments("lccc_base_test.jsonl.gz", EXTRA / "lccc_comments_test.jsonl", "lccct", seen)


def _comments(source: str, path: Path, prefix: str, seen: set) -> None:
    if path.exists():
        raise SystemExit(f"{path} exists: the comments are chosen once")
    pool = []
    with gzip.open(RAW / "lccc" / source, "rt", encoding="utf-8") as f:
        for d, line in enumerate(f):
            turns = ["".join(t.split()) for t in json.loads(line)]
            if len(turns) < 2 or any(any("a" <= c.lower() <= "z" for c in t) for t in turns[:2]):
                continue
            reply = prepare_post({"id": f"{prefix}-{d:06d}", "source": "lccc", "pair": "zh-en", "date": "2020-08",
                                  "raw": turns[1]})
            if reply["reasons"] or reply["has_latin"] or reply["text"] in seen:
                continue
            seen.add(reply["text"])
            pool.append({"id": reply["id"], "group_id": reply["id"], "source": "lccc", "pair": "zh-en",
                         "provenance": "human", "condition": "mono", "version": "original", "date": "2020-08",
                         "text": reply["text"], "tokens": reply["tokens"], "post": turns[0]})
    rng = random.Random(SEED)
    chosen = sorted(rng.sample(pool, min(N_COMMENTS, len(pool))), key=lambda r: r["id"])
    write_jsonl(chosen, path)
    print(f"{len(pool):,} usable replies in {source}; kept {len(chosen)} -> {path}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("build", "generate", "comments", "comments-test", "human-cs"))
    args = parser.parse_args(argv)
    {"build": cmd_build, "generate": cmd_generate, "comments": cmd_comments, "comments-test": cmd_comments_test,
     "human-cs": cmd_human_cs}[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
