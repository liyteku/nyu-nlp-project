"""A second attack for the detector lab (29 Nov): the bot operator has an LLM rewrite each comment
so that it reads as if a person had typed it.

A rewriter model rewrites every plain Q4 comment, of all four generators, with EDIT_HUMANIZE
(csdetect/generation/attack_prompts.py, version h1): more colloquial and casual, same meaning and
length, Chinese only, so that only the style changes. The check is that of Q4's "syn" edit
(scripts/attack.py check_edit): no Latin letter, changed, about as many tokens as the plain
comment, at most three attempts. Two rewriters:

  deepseek-flash   DeepSeek-V4.1-Flash through its API (thinking off): the cheap model a bot runs on;
                   but it is also the generator the lab's detectors were trained on
  gemma-4-e4b      Gemma 4 E4B on llama-server (as in scripts/generate_local.py): a model that no
                   variant has seen, so the fairer test of the fine-tuned detectors

    python scripts/humanize_attack.py generate --limit 12   # a pilot: read the rewrites first
    python scripts/humanize_attack.py generate [--rewriter gemma-4-e4b]
    python scripts/humanize_attack.py assemble [--rewriter gemma-4-e4b]
    python scripts/humanize_attack.py style      # modal particles: plain, rewrites, human replies
        # -> data/processed/extra/attack_humanize.jsonl (DeepSeek), attack_humanize_gemma4.jsonl

Each record keeps the id of the plain comment it rewrites (meta["plain_id"]) and that comment's
fold. The lab's battery compares the flag rates of the rewrites of fold 0 with those of their plain
comments (scripts/detector_lab.py); fold 1 is for the final run only. Nothing here is fitted: the
rewrites are written before any detector scores them.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import attack  # noqa: E402
from csdetect.codeswitch import script_tags  # noqa: E402
from csdetect.data.candidates import cs_level  # noqa: E402
from csdetect.data.normalize import anonymize, normalize  # noqa: E402
from csdetect.data.tokenizer import tokenize  # noqa: E402
from csdetect.generation import attack_prompts as ap  # noqa: E402
from csdetect.generation import generate as gen  # noqa: E402
from csdetect.io import read_jsonl, write_jsonl  # noqa: E402

REWRITERS = ("deepseek-flash", "gemma-4-e4b")
EXTRA = REPO_ROOT / "data" / "processed" / "extra"


def pass_path(rewriter: str) -> Path:
    return attack.OUT / "main" / f"humanize_{rewriter}.jsonl"


def out_file(rewriter: str, config: dict) -> Path:
    """attack_humanize.jsonl for DeepSeek (the first rewriter), attack_humanize_<short>.jsonl otherwise."""
    return EXTRA / ("attack_humanize.jsonl" if rewriter == "deepseek-flash"
                    else f"attack_humanize_{config['models'][rewriter]['short']}.jsonl")


def record_suffix(rewriter: str, config: dict) -> str:
    return "humanize" if rewriter == "deepseek-flash" else f"humanize_{config['models'][rewriter]['short']}"


def plain_comments() -> list[dict]:
    return [r for r in read_jsonl(attack.ATTACK_DATA / "ai_attack_main.jsonl") if r["attack_condition"] == "plain"]


def cmd_generate(args, config) -> None:
    todo = plain_comments()[: args.limit] if args.limit else plain_comments()
    name = args.rewriter
    model = config["models"][name]
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    log = gen.Log(attack.OUT / "logs" / f"{stamp}_humanize_main_{name}.jsonl")
    server = None
    if model.get("api"):  # DeepSeek's API: only the key in .env is sent
        os.environ.pop("CSDETECT_LLAMA_KEY", None)
        client = gen.LocalClient(config["attack"]["api"], cache_dir=attack.OUT / "cache")
        workers = config["attack"]["api"].get("workers", 8)
        print(f"{len(todo)} plain comments; balance before: {attack.api_balance(config)}", flush=True)
    else:
        from csdetect.generation.server import LlamaServer

        client = gen.LocalClient(config["server"], cache_dir=attack.OUT / "cache")
        server, workers = LlamaServer(dict(config["server"], parallel=args.parallel)), args.parallel
        print(f"{len(todo)} plain comments; rewriter {name} on llama-server", flush=True)

    def one(r):
        prompt = ap.humanize_prompt(r["text_raw"])
        return r["id"], gen._attempts(client, name, model, lambda attempt: prompt,
                                      attack.check_edit("syn", r["text"]),
                                      ("humanize", ap.HUMANIZE_VERSION, name, r["id"]), log, "humanize",
                                      r["id"], 512)

    results = {}
    try:
        if server is not None:
            server.start(name, model)
        with cf.ThreadPoolExecutor(workers) as ex:
            for rid, out in ex.map(one, todo):
                results[rid] = out
    finally:
        if server is not None:
            server.stop()
    attack.save_pass(pass_path(name), results)
    print(json.dumps(gen.summarize_log(log.path), indent=2, ensure_ascii=False))
    if model.get("api"):
        print(f"balance after: {attack.api_balance(config)}", flush=True)


def cmd_assemble(args, config) -> None:
    plains = {r["id"]: r for r in plain_comments()}
    name = args.rewriter
    model = config["models"][name]
    suffix = record_suffix(name, config)
    records = []
    for rid, out in sorted(attack.load_pass(pass_path(name)).items()):
        if not out:
            continue
        p = plains[rid]
        text = normalize(out["raw"])
        tokens = tokenize(text)
        entry = attack._cache_entry(out)
        response = entry["response"] if model.get("api") else {}
        records.append({
            "id": f"{rid}.{suffix}", "group_id": p["group_id"], "set": "main", "fold": p["fold"],
            "source": p["source"], "pair": "zh-en", "provenance": "ai", "attack_condition": suffix,
            "generator": p["generator"], "date": entry["time_utc"][:10], "text": text,
            "text_raw": anonymize(out["raw"]), "tokens": tokens, "lang_tags": script_tags(tokens),
            "cs_level": cs_level(tokens),
            "meta": {"plain_id": rid, "rewriter": name, "prompt": ap.HUMANIZE_VERSION, "model": p["generator"],
                     "model_file": model.get("file"), "quantization": model.get("quantization"),
                     "sampling": model.get("sampling", {}), "request_extras": model.get("extra_body", {}),
                     "seed": out["seed"], "attempt": out["attempt"], "cache_key": out["cache_key"],
                     **({"response_model": response.get("model")} if response else {})}})
    path = out_file(name, config)
    write_jsonl(records, path)
    print(f"{len(records)} of {len(plains)} plain comments rewritten by {name} -> {path}")
    print(dict(Counter((r["fold"], r["generator"]) for r in records)))


PARTICLES = "啊吧嘛呢呀哈啦咯哦"  # sentence-final modal particles


def cmd_style(args, config) -> None:
    """results/tables/attack_humanize_style.json: how often the plain comments, the rewrites and
    the human LCCC replies (dev) use a modal particle; fold 0, for the lab's discussion."""
    texts = {"plain": [r["text"] for r in plain_comments() if r["fold"] == 0],
             "human_replies": [r["text"] for r in read_jsonl(EXTRA / "lccc_comments.jsonl")]}
    for name in REWRITERS:
        path = out_file(name, config)
        if path.exists():
            texts[name] = [r["text"] for r in read_jsonl(path) if r["fold"] == 0]
    out = {}
    for key, values in texts.items():
        hits = [sum(text.count(ch) for ch in PARTICLES) for text in values]
        out[key] = {"texts": len(values), "share_with_particle": round(sum(h > 0 for h in hits) / len(values), 4),
                    "per_100_chars": round(100 * sum(hits) / sum(len(t) for t in values), 2)}
    path = REPO_ROOT / "results" / "tables" / "attack_humanize_style.json"
    path.write_text(json.dumps({"particles": PARTICLES, **out}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("generate", "assemble", "style"))
    parser.add_argument("--rewriter", choices=REWRITERS, default="deepseek-flash")
    parser.add_argument("--limit", type=int, default=0, help="generate: only the first N comments (a pilot)")
    parser.add_argument("--parallel", type=int, default=4, help="generate, local rewriter: parallel requests")
    args = parser.parse_args(argv)
    config = gen.load_config(gen.CONFIG_PATH)
    attack_config = json.loads(attack.ATTACK_CONFIG.read_text(encoding="utf-8"))
    config = {**config, "models": {**config["models"], **attack_config["models"]}, "attack": attack_config}
    {"generate": cmd_generate, "assemble": cmd_assemble, "style": cmd_style}[args.command](args, config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
