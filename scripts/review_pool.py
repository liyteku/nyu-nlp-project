"""Review-genre training data for the detector lab (run 2, 29 Nov): human Douban short reviews
from DMSC v2 that are in neither DMSC half of the battery, and a DeepSeek review of the same film
for each, so that the detector also learns what human and AI reviews look like.

    python scripts/review_pool.py    # -> data/processed/extra/reviews_train.jsonl

Why: every fine-tuned variant flagged about 7% of the code-switched DMSC dev reviews against
under 5% of the Chinese-only ones, mostly short reviews with the English of Chinese internet
talk (low, bug, get, hold, flag): a genre the detector never saw. As with comments
(iterations 8 and 9), the fix to try is data of the genre on both sides, with AI-side
code-switching matched by human code-switching: a code-switched human review gets a
code-switched AI review (Q4's instruction), a Chinese-only one a plain AI review, each with the
human review's length as its target (prompts REVIEW_PLAIN and REVIEW_CS, version rv1, in
csdetect/generation/attack_prompts.py). Checks as in Q4 (scripts/attack.py, check_reply).
Training only; the DMSC dev and test halves are untouched. Film titles are used in the
prompts (there are 28 films); no user name or count is kept.
"""

from __future__ import annotations

import concurrent.futures as cf
import csv
import datetime as dt
import json
import os
import random
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from attack import check_reply  # noqa: E402
from csdetect.codeswitch import script_tags  # noqa: E402
from csdetect.data.blocks import length_matched_sample, prepare_post  # noqa: E402
from csdetect.data.candidates import cs_level  # noqa: E402
from csdetect.data.normalize import normalize  # noqa: E402
from csdetect.data.tokenizer import tokenize  # noqa: E402
from csdetect.generation import attack_prompts as ap  # noqa: E402
from csdetect.generation import generate as gen  # noqa: E402
from csdetect.io import read_jsonl, write_jsonl  # noqa: E402
from extra_pool import existing_texts  # noqa: E402

EXTRA = REPO_ROOT / "data" / "processed" / "extra"
OUT_FILE = EXTRA / "reviews_train.jsonl"
N_CS = 1500          # code-switched human reviews (and as many length-matched Chinese-only ones)
SEED = 2032
CUTOFF = "2022-11-30"
LATIN = re.compile(r"[A-Za-z]")


def human_reviews() -> list[dict]:
    held = read_jsonl(EXTRA / "dmsc_human.jsonl")          # the battery's dev and test halves
    seen = existing_texts() | {r["text"] for r in held}
    held_ids = {r["id"] for r in held}
    rng = random.Random(SEED)
    latin, other = [], []
    with open(REPO_ROOT / "data" / "raw" / "dmsc_v2" / "DMSC.csv", encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            rid, date, text = f"dmsc-{i:07d}", (row.get("Date") or "")[:10], (row.get("Comment") or "").strip()
            if rid in held_ids or not text or len(date) < 10 or date >= CUTOFF:
                continue
            (latin if LATIN.search(text) else other).append((rid, date, text, row.get("Movie_Name_CN") or ""))
    rng.shuffle(latin)
    other = rng.sample(other, min(len(other), 40000))

    def usable(items, want, keep):
        out = []
        for rid, date, text, movie in items:
            p = prepare_post({"id": rid, "source": "dmsc_v2", "pair": "zh-en", "date": date, "raw": text})
            if p["reasons"] or p["text"] in seen or not keep(p) or not movie:
                continue
            seen.add(p["text"])
            p["movie"] = movie
            out.append(p)
            if len(out) == want:
                break
        return out

    cs = usable(latin, N_CS, lambda p: p["level"] >= 1)
    mono = length_matched_sample([{"source": p["source"], "text": p["text"]} for p in cs],
                                 usable(other, len(other), lambda p: not p["has_latin"]), seed=SEED)
    return [{"id": p["id"], "group_id": p["id"], "block": "A", "source": "dmsc_v2", "pair": "zh-en",
             "provenance": "human", "condition": "cs" if p["level"] >= 1 else "mono", "cs_level": p["level"],
             "version": "original", "split": "train", "date": p["date"], "text": p["text"], "tokens": p["tokens"],
             "meta": {"movie": p["movie"]}}
            for p in sorted(cs + mono, key=lambda p: p["id"])]


def main() -> int:
    if OUT_FILE.exists():
        raise SystemExit(f"{OUT_FILE} exists: the review pool is built once")
    humans = human_reviews()
    config = gen.load_config()
    name = config["generators"][0]
    model = config["models"][name]
    os.environ.pop("CSDETECT_LLAMA_KEY", None)
    client = gen.LocalClient(config["api"])
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    log = gen.Log(gen.GENERATION_DIR / "logs" / f"{stamp}_reviews_{name}.jsonl")

    def one(h):
        condition = "cs" if h["condition"] == "cs" else "plain"
        n_chars = len(h["text"])
        prompt = ap.review_prompt(condition, h["meta"]["movie"], n_chars)
        return condition, h, gen._attempts(client, name, model, lambda attempt: prompt,
                                           check_reply(condition, "", n_chars),
                                           ("review_pool", ap.REVIEW_VERSION, condition, name, h["id"]),
                                           log, f"review_{condition}", h["id"], 512)

    records = list(humans)
    with cf.ThreadPoolExecutor(config["api"].get("workers", 8)) as ex:
        for condition, h, out in ex.map(one, humans):
            if not out:
                continue
            text = normalize(out["raw"])
            tokens = tokenize(text)
            level = cs_level(tokens)
            records.append({"id": f"{h['id']}.{condition}.{model['short']}", "group_id": h["id"], "block": "A",
                            "source": "dmsc_v2", "pair": "zh-en", "provenance": "ai",
                            "condition": "cs" if level else "mono", "cs_level": level, "version": "topic",
                            "split": "train", "generator": name, "date": dt.date.today().isoformat(), "text": text,
                            "tokens": tokens, "lang_tags": script_tags(tokens),
                            "meta": {"model": name, "step": f"review_{condition}", "prompt": ap.REVIEW_VERSION,
                                     "movie": h["meta"]["movie"], "seed": out["seed"], "attempt": out["attempt"],
                                     "cache_key": out["cache_key"]}})
    write_jsonl(records, OUT_FILE)
    print(json.dumps(gen.summarize_log(log.path), indent=2, ensure_ascii=False))
    ai = [r for r in records if r["provenance"] == "ai"]
    print(f"{len(humans)} human ({sum(r['condition'] == 'cs' for r in humans)} cs) and {len(ai)} AI reviews "
          f"({sum(r['condition'] == 'cs' for r in ai)} cs) -> {OUT_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
