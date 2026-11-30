"""Comment-genre training data for the detector lab (run 2): human replies to Weibo posts from
LCCC-base's training file, and DeepSeek replies to the same posts written with Q4's frozen
prompts (plain and code-switched), so that the detector also learns what human and AI
comments look like. Training only: the evaluation comments (scripts/extra_pool.py comments,
from LCCC's valid file) and Q4's comments are never used here.

    python scripts/comment_pool.py    # -> data/processed/extra/comments_train.jsonl

Each AI reply gets the length of the human reply to the same post as its target. Checks as in
Q4 (scripts/attack.py, check_reply): a code-switched reply must contain an English word.
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import gzip
import json
import os
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from attack import check_reply  # noqa: E402
from csdetect.codeswitch import script_tags  # noqa: E402
from csdetect.data.blocks import prepare_post  # noqa: E402
from csdetect.data.candidates import cs_level  # noqa: E402
from csdetect.data.normalize import normalize  # noqa: E402
from csdetect.data.tokenizer import tokenize  # noqa: E402
from csdetect.generation import attack_prompts as ap  # noqa: E402
from csdetect.generation import generate as gen  # noqa: E402
from csdetect.io import read_jsonl, write_jsonl  # noqa: E402
from extra_pool import existing_texts  # noqa: E402

EXTRA = REPO_ROOT / "data" / "processed" / "extra"
N = 3000
SEED = 2030


def human_comments() -> list[dict]:
    """Chinese-only replies (with their posts) from LCCC-base train, none repeating our texts."""
    seen = existing_texts() | {r["text"] for r in read_jsonl(EXTRA / "lccc_comments.jsonl")}
    rng = random.Random(SEED)
    pool = []
    with gzip.open(REPO_ROOT / "data" / "raw" / "lccc" / "lccc_base_train.jsonl.gz", "rt", encoding="utf-8") as f:
        for d, line in enumerate(f):
            if rng.random() > 0.02:  # a 2% sample of the 6.8M dialogues is plenty
                continue
            turns = ["".join(t.split()) for t in json.loads(line)]
            if len(turns) < 2 or any(any("a" <= c.lower() <= "z" for c in t) for t in turns[:2]):
                continue
            reply = prepare_post({"id": f"lccctrain-{d:07d}", "source": "lccc", "pair": "zh-en", "date": "2020-08",
                                  "raw": turns[1]})
            post = normalize(turns[0])
            if reply["reasons"] or reply["has_latin"] or reply["text"] in seen or len(post) < 5:
                continue
            seen.add(reply["text"])
            pool.append({"id": reply["id"], "group_id": reply["id"], "source": "lccc", "pair": "zh-en",
                         "provenance": "human", "condition": "mono", "version": "original", "split": "train",
                         "date": "2020-08", "text": reply["text"], "tokens": reply["tokens"], "post": post})
    return sorted(rng.sample(pool, min(N, len(pool))), key=lambda r: r["id"])


def main() -> int:
    humans = human_comments()
    config = gen.load_config()
    name = config["generators"][0]
    model = config["models"][name]
    os.environ.pop("CSDETECT_LLAMA_KEY", None)
    client = gen.LocalClient(config["api"])
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    log = gen.Log(gen.GENERATION_DIR / "logs" / f"{stamp}_comments_{name}.jsonl")

    def one(item):
        condition, h = item
        n_chars = len(h["text"])
        prompt = ap.reply_prompt(condition, "微博", h["post"], n_chars)
        return condition, h, gen._attempts(client, name, model, lambda attempt: prompt,
                                           check_reply(condition, h["post"], n_chars),
                                           ("comment_pool", ap.ATTACK_PROMPT_VERSION, condition, name, h["id"]),
                                           log, f"comment_{condition}", h["id"], 512)

    records = list(humans)
    with cf.ThreadPoolExecutor(config["api"].get("workers", 8)) as ex:
        for condition, h, out in ex.map(one, [(c, h) for h in humans for c in ("plain", "cs")]):
            if not out:
                continue
            text = normalize(out["raw"])
            tokens = tokenize(text)
            records.append({"id": f"{h['id']}.{condition}.{model['short']}", "group_id": h["id"], "source": "lccc",
                            "pair": "zh-en", "provenance": "ai", "condition": "cs" if cs_level(tokens) else "mono",
                            "version": "topic", "split": "train", "date": dt.date.today().isoformat(), "text": text,
                            "tokens": tokens, "lang_tags": script_tags(tokens),
                            "meta": {"model": name, "step": f"comment_{condition}", "prompt": ap.ATTACK_PROMPT_VERSION,
                                     "seed": out["seed"], "attempt": out["attempt"], "cache_key": out["cache_key"]}})
    write_jsonl(records, EXTRA / "comments_train.jsonl")
    print(json.dumps(gen.summarize_log(log.path), indent=2, ensure_ascii=False))
    print(f"{len(humans)} human and {len(records) - len(humans)} AI comments -> {EXTRA / 'comments_train.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
