"""v2 generation (docs/v2_plan.md): the new AI texts of data/processed/v2/plan.jsonl, through
OpenRouter, with the study's prompts and checks.

1. describe: a one-sentence description (prompt d1, DeepSeek-V4.1-Flash) of every human post that
   a planned "post" needs and that run 2 did not describe (the RedNote chunks).
2. write: every planned text, up to three attempts each:
   post    the v1 write prompt on the platform (微博, Reddit 的中文社区, 小红书), code-switched or
           Chinese-only like its human post (generate.check_post: level >= 1, or no Latin letter;
           length within 0.5-1.6 times the human post; the Block A format filters)
   reply   Q4's plain comment prompt on the LCCC post, Chinese-only like the human reply
   review  run 2's Douban review prompt on the film, code-switched or Chinese-only like the human review

Requests are cached (data/raw/generation/v2_cache/), so a rerun only pays for what is missing; it
stops scheduling once the spend reported by OpenRouter reaches the budget in configs/v2.json. The
key is read from .env (OPENROUTER_API_KEY) and never written anywhere.

    python scripts/v2_generate.py --dry-run     # counts and the projected cost, no request
    python scripts/v2_generate.py               # describe + write -> data/processed/v2/ai_openrouter.jsonl
    python scripts/v2_generate.py --supplement  # plan_supplement.jsonl -> ai_openrouter_supplement.jsonl
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import sys
import threading
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from attack import strip_label  # noqa: E402
from csdetect.data.tokenizer import tokenize  # noqa: E402
from csdetect.data.normalize import normalize  # noqa: E402
from csdetect.generation import attack_prompts as ap  # noqa: E402
from csdetect.generation import generate as gen  # noqa: E402
from csdetect.generation import prompts  # noqa: E402
from csdetect.generation.clean import clean_output, reject_reason  # noqa: E402
from csdetect.io import read_jsonl, write_jsonl  # noqa: E402

CONFIG = json.loads((REPO_ROOT / "configs" / "v2.json").read_text(encoding="utf-8"))
V2 = REPO_ROOT / "data" / "processed" / "v2"
CACHE = gen.GENERATION_DIR / "v2_cache"
LOGS = gen.GENERATION_DIR / "logs"
PLATFORM = {"weibo_senti_100k": "微博", "simplifyweibo_4_moods": "微博", "reddit_china_irl": "Reddit 的中文社区",
            "rednote_vibe": "小红书"}


class Spend:
    """The running cost reported by OpenRouter (usage.cost), across threads."""

    def __init__(self, budget: float):
        self.budget, self.total, self.lock = budget, 0.0, threading.Lock()

    def add(self, entry: dict) -> None:
        cost = ((entry.get("response") or {}).get("usage") or {}).get("cost") or 0.0
        with self.lock:
            self.total += float(cost)

    def over(self) -> bool:
        with self.lock:
            return self.total >= self.budget


class CountingClient(gen.LocalClient):
    """LocalClient that adds every reply's cost to ``spend`` (cached replies cost nothing again,
    but they are counted once so that the budget covers the whole run)."""

    def __init__(self, spend: Spend, **kw):
        super().__init__(**kw)
        self.spend = spend

    def request(self, model, prompt, seed, max_tokens=512):
        entry = super().request(model, prompt, seed, max_tokens)
        self.spend.add(entry)
        return entry


def model_dict(name: str) -> dict:
    m = CONFIG["models"][name]
    return {"api_model": m["api_model"], "sampling": {}, "extra_body": m["extra_body"]}


def mono_or_cs_check(condition: str, context: str, target_chars: int):
    """Replies and reviews: the main checks, as for Q4's comments; Chinese-only ones (the human
    side has no Latin letter) may not contain a Latin letter, code-switched ones need an English word."""
    def check(reply):
        cleaned = clean_output(strip_label(reply))
        if cleaned is None:
            return None, None, "refusal_or_empty"
        text = normalize(cleaned)
        reason = reject_reason(text, "cs" if condition == "cs" else "mono", human_text=context or None, raw=cleaned,
                               target_chars=target_chars, length_window=gen.LENGTH_WINDOW, block_a=True)
        if reason is None and not gen.BLOCK_A_CHARS[0] <= len(text) <= gen.BLOCK_A_CHARS[1]:
            reason = "length"
        return cleaned, text, reason
    return check


def describe(items: list[dict], client, log, workers: int) -> dict[str, str]:
    """Descriptions of the human posts that planned posts need, keyed by group."""
    path = V2 / "descriptions.jsonl"
    done = {r["group"]: r for r in read_jsonl(path)} if path.exists() else {}
    need = {}
    for i in items:
        if i["kind"] == "post" and not i["topic"] and i["group"] not in done:
            need[i["group"]] = i
    name = CONFIG["describer"]
    model = model_dict(name)

    def one(i):
        if client.spend.over():
            return i["group"], None
        try:
            out = gen._attempts(client, name, model, lambda attempt: prompts.describe_prompt("zh-en", i["human_text"]),
                                gen.check_description(i["human_text"]), ("v2-describe", i["group"]), log, "describe",
                                i["group"], 300)
        except Exception as err:  # noqa: BLE001
            log.write(group_id=i["group"], step="describe", model=name, error=repr(err)[:300])
            out = None
        return i["group"], out

    with cf.ThreadPoolExecutor(workers) as pool:
        for group, out in pool.map(one, need.values()):
            if out:
                done[group] = {"group": group, "topic": out["text"], "describer": name, "attempt": out["attempt"],
                               "cache_key": out["cache_key"]}
    write_jsonl(done.values(), path)
    return {g: r["topic"] for g, r in done.items()}


def write_one(i: dict, topics: dict[str, str], client, log) -> dict | None:
    name = i["model"]
    model = model_dict(name)
    cond = i["condition"]
    if i["kind"] == "post":
        topic = i["topic"] or topics.get(i["group"])
        if not topic:
            return None
        prompt = prompts.write_prompt("zh-en", cond, PLATFORM[i["source"]], topic, i["target_chars"], i["n_english"])
        check = gen.check_post(cond, i["human_text"], i["target_chars"], "A",
                               target_english=i["n_english"] if cond == "cs" else None)
    elif i["kind"] == "reply":
        topic = None
        prompt = ap.reply_prompt("plain", "微博", i["post"], i["target_chars"])
        check = mono_or_cs_check("mono", i["post"], i["target_chars"])
    else:  # review
        topic = None
        prompt = ap.review_prompt("cs" if cond == "cs" else "plain", i["movie"], i["target_chars"])
        check = mono_or_cs_check(cond, "", i["target_chars"])
    if client.spend.over():
        return None
    try:
        out = gen._attempts(client, name, model, lambda attempt: prompt, check, ("v2", i["plan_id"]), log,
                            f"v2_{i['kind']}", i["group"],
                            CONFIG["models"][name].get("max_tokens", CONFIG["generation"]["max_tokens"]))
    except Exception as err:  # noqa: BLE001 - one model's outage must not stop the others
        log.write(group_id=i["group"], step=f"v2_{i['kind']}", model=name, error=repr(err)[:300])
        return None
    if out is None:
        return None
    m = CONFIG["models"][name]
    return {
        "id": f"{i['human_id']}.v2.{name}", "group_id": i["human_id"], "block": "A", "pair": "zh-en",
        "source": i["source"], "provenance": "ai", "condition": cond, "version": {"post": "topic"}.get(i["kind"], i["kind"]),
        "date": dt.date.today().isoformat(), "generator": f"openrouter.ai/{m['api_model']}", "split": i["split"],
        "text": out["text"], "text_raw": out["raw"], "tokens": tokenize(out["text"]),
        "meta": {"model": name, "family": m["family"], "role": m["role"], "api_model": m["api_model"],
                 "kind": i["kind"], "prompt": prompts.PROMPT_VERSION if i["kind"] == "post" else
                 (ap.REVIEW_VERSION if i["kind"] == "review" else ap.ATTACK_PROMPT_VERSION),
                 "topic": topic, "describer": CONFIG["describer"] if topic and not i["topic"] else ("deepseek-flash" if topic else None),
                 "attempt": out["attempt"], "seed": out["seed"], "cache_key": out["cache_key"],
                 "request_extras": m["extra_body"], "v2_platform": i["platform"], "v2_group": i["group"],
                 "v2_pool": "openrouter", "v1_evaluated": False, "v1_split": None},
    }


def main(argv=None) -> int:
    ap_ = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap_.add_argument("--dry-run", action="store_true")
    ap_.add_argument("--workers", type=int, default=16)
    ap_.add_argument("--pilot", action="store_true", help="one planned text per platform and model only")
    ap_.add_argument("--supplement", action="store_true",
                     help="the training-only DeepSeek texts of plan_supplement.jsonl -> ai_openrouter_supplement.jsonl")
    ap_.add_argument("--attempts", type=int, default=gen.MAX_ATTEMPTS,
                     help="attempts per text; a rerun with more reuses the cached first ones")
    args = ap_.parse_args(argv)
    gen.MAX_ATTEMPTS = args.attempts
    suffix = "_supplement" if args.supplement else ""
    items = read_jsonl(V2 / f"plan{suffix}.jsonl")
    if args.pilot:
        first = {}
        for i in items:
            first.setdefault((i["platform"], i["model"], i["topic"] is None), i)
        items = list(first.values())
    if args.dry_run:
        print(Counter(i["model"] for i in items))
        print("descriptions needed:", len({i["group"] for i in items if i["kind"] == "post" and not i["topic"]}))
        return 0
    spend = Spend(CONFIG["supplement"]["budget_usd"] if args.supplement else CONFIG["openrouter"]["budget_usd"])
    client = CountingClient(spend, server={"base_url": CONFIG["openrouter"]["base_url"],
                                           "token_env": CONFIG["openrouter"]["token_env"]}, cache_dir=CACHE, timeout=180)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    log = gen.Log(LOGS / f"v2_generate{suffix}_{stamp}.jsonl")
    topics = describe(items, client, log, args.workers)
    print(f"descriptions: {len(topics)}; spend so far ${spend.total:.3f}", flush=True)
    out_path = V2 / f"ai_openrouter{suffix}.jsonl"
    records = {r["id"]: r for r in read_jsonl(out_path)} if out_path.exists() else {}
    todo = [i for i in items if f"{i['human_id']}.v2.{i['model']}" not in records]
    done = 0
    with cf.ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(write_one, i, topics, client, log) for i in todo]
        for f in cf.as_completed(futures):
            r = f.result()
            done += 1
            if r:
                records[r["id"]] = r
            if done % 500 == 0:
                print(f"{done}/{len(todo)} done, {len(records)} accepted, spend ${spend.total:.3f}", flush=True)
                write_jsonl(records.values(), out_path)
    write_jsonl(records.values(), out_path)
    by_model = defaultdict(lambda: [0, 0])
    for i in items:
        by_model[i["model"]][0] += 1
        by_model[i["model"]][1] += f"{i['human_id']}.v2.{i['model']}" in records
    summary = {"planned": len(items), "accepted": len(records), "spend_usd": round(spend.total, 4),
               "by_model": {m: {"planned": p, "accepted": a, "rate": round(a / p, 3)} for m, (p, a) in sorted(by_model.items())},
               "log": str(log.path.relative_to(REPO_ROOT))}
    (V2 / f"generation_summary{suffix}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
