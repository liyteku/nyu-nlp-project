"""Generate the Korean AI comments through OpenRouter (docs/korean_plan.md, step 4).

    python scripts/ko_generate.py --dry-run    # counts per model and set, no request
    python scripts/ko_generate.py --pilot      # 5 groups per set and condition: read them before the full run
    python scripts/ko_generate.py              # everything -> data/processed/ko/ai_*.jsonl

For every human original of Block C (dev and test) and of the training pool:

1. ``describe``: the describer (configs/korean.json) writes one Korean sentence on what the
   comment says and its tone, with no English word (checked), so the writer cannot copy
   the human's English.
2. ``write``: the group's generator (assigned evenly per source, condition and set) writes a
   new comment from that sentence, given the platform, the human comment's length and its
   number of English words (prompts k1). Code-switched outputs need Korean rule level >= 1
   and at most 3 English words more than the human comment; Korean-only outputs may not
   contain a Latin letter; both pass the Block C filters (``csdetect.korean.clean``).

Up to three attempts per step; then the group's AI side is dropped and logged. Outputs are
never edited. Requests are cached under data/raw/generation/ko_cache/, so a rerun pays only
for what is missing, and the run stops scheduling once OpenRouter's reported spend reaches
the budget. The key is read from .env (OPENROUTER_API_KEY) and never written anywhere.

Human comments are sent to the API: use a paid provider only (the project's rule), never a
free tier that may train on its inputs.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import sys
import threading
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from csdetect.codeswitch import script_tags  # noqa: E402
from csdetect.data.normalize import anonymize  # noqa: E402
from csdetect.data.tokenizer import tokenize  # noqa: E402
from csdetect.generation import generate as gen  # noqa: E402
from csdetect.io import read_jsonl, write_jsonl  # noqa: E402
from csdetect.korean import clean, prompts, rule  # noqa: E402
from csdetect.schema import validate_records  # noqa: E402

CONFIG = json.loads((REPO_ROOT / "configs" / "korean.json").read_text(encoding="utf-8"))
KO = REPO_ROOT / "data" / "processed" / "ko"
CACHE = gen.GENERATION_DIR / "ko_cache"
LOGS = gen.GENERATION_DIR / "logs"
SETS = {"dev": "block_c_dev.jsonl", "test": "block_c_test.jsonl", "train_pool": "train_pool.jsonl"}
DESCRIBE_INSTRUCTION = prompts.describe_prompt("").split("\n")[0]


class BudgetClient(gen.LocalClient):
    """The shared client (cache, retries), adding up OpenRouter's reported cost per reply."""

    def __init__(self, budget: float, **kw):
        super().__init__(**kw)
        self.budget, self.spent, self._lock = budget, 0.0, threading.Lock()

    def request(self, model, prompt, seed, max_tokens=512):
        entry = super().request(model, prompt, seed, max_tokens)
        cost = ((entry.get("response") or {}).get("usage") or {}).get("cost") or 0.0
        with self._lock:
            self.spent += float(cost)
        return entry

    def over(self) -> bool:
        with self._lock:
            return self.spent >= self.budget


def model_dict(name: str) -> dict:
    m = CONFIG["models"][name]
    return {"api_model": m["api_model"], "sampling": {}, "extra_body": m["extra_body"]}


def load_originals(pilot: bool) -> list[dict]:
    originals = []
    for name, file in SETS.items():
        path = KO / file
        if not path.exists():
            continue
        # the Latin control group is human-only: no AI comment is written from it
        records = [r for r in read_jsonl(path) if r["version"] == "original"
                   and r.get("meta", {}).get("ko_group") != "latin_control"]
        for r in records:
            r.setdefault("meta", {})["ko_set"] = name
        if pilot:
            picked = Counter()
            keep = []
            for r in sorted(records, key=lambda r: r["id"]):
                if picked[r["condition"]] < 5:
                    picked[r["condition"]] += 1
                    keep.append(r)
            records = keep
        originals += records
    if not originals and pilot:
        originals = pilot_from_verified()
    if not originals:
        raise SystemExit("no Block C records: run scripts/ko_build.py first")
    return originals


def pilot_from_verified(per_source: int = 5) -> list[dict]:
    """Pilot inputs before Block C is built: hand-verified code-switched comments
    (data/annotation/ko_verified_*.jsonl) and, for each, a Korean-only comment of the same
    source and nearest length (no Latin letter). Only for reading the prompts' outputs."""
    import random
    from csdetect.korean import rule
    from csdetect.korean.loaders import load_korean

    ann = REPO_ROOT / "data" / "annotation"
    verified = {r["id"]: r["level"] for f in sorted(ann.glob("ko_verified_*.jsonl")) for r in read_jsonl(f)}
    if not verified:
        raise SystemExit("no verified comments: run scripts/ko_verify.py tally first")
    posts = load_korean(REPO_ROOT / "data" / "raw", CONFIG["sources"])
    rng = random.Random(CONFIG["seed"])
    out = []
    for source in CONFIG["sources"]:
        cs_ids = sorted(i for i in verified if i.startswith(source + "-"))
        by_id = {p["id"]: p for p in posts if p["source"] == source}
        mono_pool = [p for p in posts if p["source"] == source and not rule.has_latin(p["raw"])]
        for pid in rng.sample(cs_ids, min(per_source, len(cs_ids))):
            cs = rule.prepare_post(by_id[pid])
            target = len(cs["text"])
            for cand in sorted(rng.sample(mono_pool, 400), key=lambda p: abs(len(p["raw"]) - target)):
                mono = rule.prepare_post(cand)
                if not mono["reasons"]:
                    break
            for p, cond, level in ((cs, "cs", verified[pid]), (mono, "mono", None)):
                r = rule.make_human_record(p, cond, level)
                r["split"] = "dev"
                r["meta"] = {"ko_set": "dev", "pilot": True}
                out.append(r)
    print(f"pilot inputs from verified comments: {len(out)} ({len(out) // 2} code-switched)", flush=True)
    return out


def assignment(originals: list[dict]) -> dict[str, str]:
    """One generator per group, evenly within each (set, source, condition)."""
    for_strata = [{**r, "block": r["meta"]["ko_set"]} for r in originals]
    return gen.assign_generators(for_strata, CONFIG["generators"], seed=CONFIG["seed"])


def describe_one(original: dict, client: BudgetClient, log: gen.Log):
    if client.over():
        return original["id"], None
    name = CONFIG["describer"]
    try:
        out = gen._attempts(client, name, model_dict(name), lambda attempt: prompts.describe_prompt(original["text"]),
                            clean.check_description_ko(original["text"], DESCRIBE_INSTRUCTION),
                            ("ko-describe", prompts.DESCRIBE_VERSION, original["id"]), log, "ko_describe",
                            original["id"], 300)
    except Exception as err:  # noqa: BLE001 - one failed request must not stop the run
        log.write(group_id=original["id"], step="ko_describe", model=name, attempt=0, reason="error", error=repr(err)[:300])
        out = None
    return original["id"], out


def write_one(original: dict, topic: str, model_name: str, client: BudgetClient, log: gen.Log) -> dict | None:
    if client.over():
        return None
    target = len(original["text"])
    if original["condition"] == "cs":
        indices, _ = rule.english_indices_ko(original["tokens"])
        target_english = max(1, len(indices))
    else:
        target_english = 0
    prompt = prompts.write_prompt(original["condition"], original["source"], topic, target, target_english)
    check = clean.check_post_ko(original["condition"], original["text"], target,
                                target_english if original["condition"] == "cs" else None)
    try:
        out = gen._attempts(client, model_name, model_dict(model_name), lambda attempt: prompt, check,
                            ("ko-write", prompts.PROMPT_VERSION, model_name, original["id"]), log, "ko_write",
                            original["id"], CONFIG["max_tokens"])
    except Exception as err:  # noqa: BLE001
        log.write(group_id=original["id"], step="ko_write", model=model_name, attempt=0, reason="error", error=repr(err)[:300])
        return None
    if out is None:
        return None
    m = CONFIG["models"][model_name]
    tokens = tokenize(out["text"], use_jieba=False)
    record = {
        "id": f"{original['id']}.topic.{model_name}", "group_id": original["id"], "block": "C", "pair": "ko-en",
        "source": original["source"], "provenance": "ai", "condition": original["condition"], "version": "topic",
        "date": dt.date.today().isoformat(), "generator": f"openrouter.ai/{m['api_model']}",
        **({"split": original["split"]} if "split" in original else {}),
        "text": out["text"], "text_raw": anonymize(out["raw"]), "tokens": tokens, "lang_tags": script_tags(tokens),
        "meta": {"model": model_name, "family": m["family"], "api_model": m["api_model"],
                 "prompt": prompts.PROMPT_VERSION, "describe_prompt": prompts.DESCRIBE_VERSION,
                 "describer": CONFIG["describer"], "topic": topic, "attempt": out["attempt"], "seed": out["seed"],
                 "cache_key": out["cache_key"], "request_extras": m["extra_body"],
                 "ko_set": original["meta"]["ko_set"], "rule_version": rule.RULE_VERSION},
    }
    if original["condition"] == "cs":
        record["cs_level"] = rule.cs_level_ko(tokens)
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    originals = load_originals(args.pilot)
    assign = assignment(originals)
    if args.dry_run:
        print("groups per set:", dict(Counter(r["meta"]["ko_set"] for r in originals)))
        print("groups per generator:", dict(Counter(assign.values())))
        print(f"requests: about {2 * len(originals)} (describe + write), more for retries")
        return 0

    client = BudgetClient(CONFIG["openrouter"]["budget_usd"], cache_dir=CACHE, timeout=180,
                          server={"base_url": CONFIG["openrouter"]["base_url"],
                                  "token_env": CONFIG["openrouter"]["token_env"]})
    if not client.token:
        raise SystemExit(f"put the OpenRouter key in .env as {CONFIG['openrouter']['token_env']}=...")
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    log = gen.Log(LOGS / f"ko_generate{'_pilot' if args.pilot else ''}_{stamp}.jsonl")

    with cf.ThreadPoolExecutor(args.workers) as pool:
        topics = {gid: out for gid, out in pool.map(lambda o: describe_one(o, client, log), originals)}
    print(f"descriptions: {sum(v is not None for v in topics.values())}/{len(originals)}; "
          f"spent ${client.spent:.3f}", flush=True)

    todo = [o for o in originals if topics.get(o["id"])]
    with cf.ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(write_one, o, topics[o["id"]]["text"], assign[o["id"]], client, log) for o in todo]
        records = [f.result() for f in futures]
    records = [r for r in records if r]

    suffix = "_pilot" if args.pilot else ""
    out_files = {"dev": f"ai_block_c_dev{suffix}.jsonl", "test": f"ai_block_c_test{suffix}.jsonl",
                 "train_pool": f"ai_train_pool{suffix}.jsonl"}
    for name, file in out_files.items():
        write_jsonl([r for r in records if r["meta"]["ko_set"] == name], KO / file)
    problems = validate_records(records)
    summary = {
        "groups": len(originals), "described": sum(v is not None for v in topics.values()),
        "accepted": len(records), "spent_usd": round(client.spent, 4),
        "by_set": dict(Counter(r["meta"]["ko_set"] for r in records)),
        "by_model": dict(Counter(r["meta"]["model"] for r in records)),
        "by_condition": dict(Counter(r["condition"] for r in records)),
        "invalid_records": len(problems),
        "log": str(log.path.relative_to(REPO_ROOT)),
        "steps": gen.summarize_log(log.path),
    }
    (KO / f"generation_summary{suffix}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "steps"}, indent=2))
    if problems:
        print("invalid records:", *problems[:10], sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
