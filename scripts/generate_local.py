"""Generate the AI texts with local models (run 1) or an API (run 2).

The models run in llama.cpp's llama-server, which speaks the OpenAI chat API
(configs/generation.json). A 6 GB GPU holds one model at a time, so each command
starts the server with one model on 127.0.0.1, runs one pass over the groups,
stops the server, and keeps the outputs in data/raw/generation/ (outside git).
Requests are cached, so every command can be stopped and run again.

    python scripts/generate_local.py pilot --groups 30            # 30 cs + 10 mono Block A train groups, every model
    python scripts/generate_local.py describe --block A           # the describer, every group
    python scripts/generate_local.py write --block A --model qwen3.5-4b
    python scripts/generate_local.py rewrite --block B --model qwen3.5-4b
    python scripts/generate_local.py held_out                     # Block A test, code-switched groups
    python scripts/generate_local.py assemble                     # AI records into data/processed/
    python scripts/generate_local.py report                       # rates per model and step
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from csdetect.data.candidates import english_word_indices  # noqa: E402
from csdetect.data.normalize import normalize  # noqa: E402
from csdetect.data.tokenizer import tokenize  # noqa: E402
from csdetect.generation import generate as gen  # noqa: E402
from csdetect.generation import prompts  # noqa: E402
from csdetect.generation.server import LlamaServer  # noqa: E402
from csdetect.io import read_jsonl, write_jsonl  # noqa: E402
from csdetect.schema import validate_records  # noqa: E402

PROCESSED = REPO_ROOT / "data" / "processed"
OUT = gen.GENERATION_DIR
SERVER: LlamaServer | None = None


# --------------------------------------------------------------------------- helpers

def load_model(config: dict, name: str, parallel: int) -> tuple[gen.LocalClient, int]:
    """Make ``name`` ready and return (client, number of parallel requests).

    A local model is served with llama-server (stopping the model served before). An API
    model (``"api": true``, DeepSeek since run 2) needs no server: the client sends the key
    from .env (``config["api"]["token_env"]``), which never goes into the cache or the logs."""
    global SERVER
    model = config["models"][name]
    if model.get("api"):
        if SERVER is not None:
            SERVER.stop()
        os.environ.pop("CSDETECT_LLAMA_KEY", None)  # a local server's key must not reach the API
        return gen.LocalClient(config["api"]), config["api"].get("workers", parallel)
    if SERVER is None:
        SERVER = LlamaServer(dict(config["server"], parallel=parallel))
    SERVER.start(name, model)
    return gen.LocalClient(config["server"]), parallel


def originals(block: str, splits=("train", "dev", "test")) -> list[dict]:
    records = []
    for split in splits:
        path = PROCESSED / f"block_{block.lower()}_{split}.jsonl"
        if path.exists():
            records += [r for r in read_jsonl(path) if r["version"] == "original"]
    if not records:
        raise SystemExit(f"no Block {block} records in {PROCESSED}: run scripts/build_data.py first")
    return records


def pass_path(block: str, step: str, model: str) -> Path:
    return OUT / f"block_{block.lower()}" / f"{step}_{model}.jsonl"


def save_pass(path: Path, results: dict) -> None:
    write_jsonl([{"group_id": g, "output": o} for g, o in sorted(results.items())], path)


def load_pass(path: Path) -> dict:
    return {r["group_id"]: r["output"] for r in read_jsonl(path)} if path.exists() else {}


def run_log(name: str) -> gen.Log:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return gen.Log(OUT / "logs" / f"{stamp}_{name}.jsonl")


# --------------------------------------------------------------------------- commands

def cmd_pilot(args, config):
    pool = originals("A", splits=("train",))
    rng = random.Random(args.seed)
    picked = []
    for source in ("weibo_senti_100k", "reddit_china_irl"):
        cs = [r for r in pool if r["source"] == source and r["condition"] == "cs"]
        mono = [r for r in pool if r["source"] == source and r["condition"] == "mono"]
        picked += rng.sample(cs, args.groups // 2) + rng.sample(mono, args.mono // 2)
    log = run_log("pilot")
    models = args.models or list(dict.fromkeys(config["generators"] + [config["held_out"]]))
    for name in models:
        if name not in config["models"]:
            raise SystemExit(f"unknown model {name}")
    timing = json.loads((OUT / "pilot" / "timing.json").read_text()) if (OUT / "pilot" / "timing.json").exists() else {}

    def timed(step, name, fn):
        started = time.time()
        result = fn()
        timing[f"{step}/{name}"] = {"seconds": round(time.time() - started, 1), "groups": len(picked)}
        return result

    describer = config["describer"]
    descriptions = load_pass(OUT / "pilot" / f"describe_{describer}.jsonl")
    for name in ([] if args.no_describe else models):  # every model describes too, to compare describers
        client, workers = load_model(config, name, args.parallel)
        described = timed("describe", name, lambda: gen.describe(picked, client, dict(config, describer=name), log,
                                                                 workers=workers))
        save_pass(OUT / "pilot" / f"describe_{name}.jsonl", described)
        if name == describer:
            descriptions = described
    if not descriptions:
        raise SystemExit(f"no descriptions by the describer {describer}: include it in --models")
    for name in models:
        client, workers = load_model(config, name, args.parallel)
        assignment = {r["id"]: name for r in picked}
        written = timed("write", name, lambda: gen.write(picked, descriptions, assignment, name, client, config, log,
                                                         workers=workers))
        save_pass(OUT / "pilot" / f"write_{name}.jsonl", written)
    write_jsonl(picked, OUT / "pilot" / "groups.jsonl")
    (OUT / "pilot" / "timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print(json.dumps(gen.summarize_log(log.path), indent=2, ensure_ascii=False))
    print(json.dumps(timing, indent=2))
    all_models = sorted({p.stem.split("_", 1)[1] for p in (OUT / "pilot").glob("write_*.jsonl")})
    pilot_samples(picked, all_models, describer)


PILOT_RUNS = {  # data/raw/generation/logs/<stamp>_pilot.jsonl: what each pilot run tried
    "20261126-153114": "1a: draft prompts; Gemma with --reasoning-budget 0",
    "20261126-153340": "1b: draft prompts; thinking off per request",
    "20261126-153717": "2: length and English-word caps in the prompt",
    "20261126-160047": "3: frozen prompts v1; Qwen",
    "20261126-162007": "4: Hunyuan-4B-Instruct, judged before the cleaner stripped its <answer> tags (see 5)",
    "20261126-173557": "5: Hunyuan-4B-Instruct judged again from the cache; InternLM3-8B-Instruct",
}


def cmd_pilot_summary(args, config):
    """results/tables/generation_pilot.json: the summary of every pilot run, from its log."""
    runs = {}
    for path in sorted((OUT / "logs").glob("*_pilot.jsonl")):
        stamp = path.stem.rsplit("_", 1)[0]
        runs[PILOT_RUNS.get(stamp, stamp)] = gen.summarize_log(path)
    out = {"note": "40 Block A train groups (30 code-switched, 10 monolingual); describer Qwen3.5-4B; "
                   "written by scripts/generate_local.py pilot-summary from data/raw/generation/logs/*_pilot.jsonl",
           "runs": runs}
    path = REPO_ROOT / "results" / "tables" / "generation_pilot.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{len(runs)} pilot runs -> {path}")


def pilot_samples(picked, models, describer):
    """A side-by-side file for reading the pilot outputs, and per-model numbers."""
    descriptions = load_pass(OUT / "pilot" / f"describe_{describer}.jsonl")
    lines = [f"# Pilot outputs (describer: {describer}; prompts {prompts.PROMPT_VERSION})", ""]
    stats = {}
    for name in models:
        written = load_pass(OUT / "pilot" / f"write_{name}.jsonl")
        diffs, ratios, counts = [], [], Counter()
        for r in picked:
            if not descriptions.get(r["id"]):
                continue  # never written: the describer failed
            counts[f"groups_{r['condition']}"] += 1
            out = written.get(r["id"])
            if not out:
                continue
            counts[f"accepted_{r['condition']}"] += 1
            text = normalize(out["raw"])  # the current normalize, as for the human post
            ratios.append(len(text) / len(r["text"]))
            if r["condition"] == "cs":
                target = max(1, len(english_word_indices(r["tokens"])))
                got = len(english_word_indices(tokenize(text)))
                diffs.append(got - target)
        stats[name] = {"accepted": counts["accepted_cs"] + counts["accepted_mono"],
                       "groups": counts["groups_cs"] + counts["groups_mono"],
                       **{k: counts[k] for k in ("accepted_cs", "groups_cs", "accepted_mono", "groups_mono")},
                       "mean_length_ratio": round(sum(ratios) / len(ratios), 2) if ratios else None,
                       "mean_english_minus_target": round(sum(diffs) / len(diffs), 2) if diffs else None}
    lines.append("```json")
    lines.append(json.dumps(stats, indent=2, ensure_ascii=False))
    lines.append("```")
    for r in picked:
        lines.append(f"## {r['id']} ({r['condition']}, {len(r['text'])} chars)")
        lines.append(f"- human: {r['text']}")
        d = descriptions.get(r["id"])
        lines.append(f"- topic: {d['text'] if d else '(describe failed)'}")
        for name in models:
            out = load_pass(OUT / "pilot" / f"write_{name}.jsonl").get(r["id"])
            lines.append(f"- {name}: {normalize(out['raw']) if out else '(rejected 3 times)'}")
        lines.append("")
    (OUT / "pilot" / "samples.md").write_text("\n".join(lines), encoding="utf-8")
    table = REPO_ROOT / "results" / "tables" / "generation_pilot_stats.json"
    all_stats = json.loads(table.read_text(encoding="utf-8")) if table.exists() else {}
    all_stats[prompts.PROMPT_VERSION] = stats  # no post text: counts and ratios only
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text(json.dumps(all_stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"samples: {OUT / 'pilot' / 'samples.md'}")


def cmd_describe(args, config):
    groups = originals(args.block)
    client, workers = load_model(config, config["describer"], args.parallel)
    log = run_log(f"describe_{args.block}")
    results = gen.describe(groups, client, config, log, workers=workers)
    save_pass(pass_path(args.block, "describe", config["describer"]), results)
    print(json.dumps(gen.summarize_log(log.path), indent=2, ensure_ascii=False))


def assignments(block: str, config: dict) -> dict:
    return gen.assign_generators(originals(block), config["generators"], seed=0)


def cmd_write(args, config):
    groups = originals(args.block)
    descriptions = load_pass(pass_path(args.block, "describe", config["describer"]))
    client, workers = load_model(config, args.model, args.parallel)
    log = run_log(f"write_{args.block}_{args.model}")
    results = gen.write(groups, descriptions, assignments(args.block, config), args.model, client, config, log,
                        workers=workers)
    save_pass(pass_path(args.block, "write", args.model), results)
    print(json.dumps(gen.summarize_log(log.path), indent=2, ensure_ascii=False))


def cmd_rewrite(args, config):
    groups = originals(args.block)
    topics = load_pass(pass_path(args.block, "write", args.model))
    client, workers = load_model(config, args.model, args.parallel)
    log = run_log(f"rewrite_{args.block}_{args.model}")
    results = gen.rewrite_mono(groups, topics, args.model, client, config, log, workers=workers)
    save_pass(pass_path(args.block, "rewrite", args.model), results)
    print(json.dumps(gen.summarize_log(log.path), indent=2, ensure_ascii=False))


def cmd_held_out(args, config):
    name = config["held_out"]
    groups = [r for r in originals("A", splits=("test",)) if r["condition"] == "cs"]
    descriptions = load_pass(pass_path("A", "describe", config["describer"]))
    client, workers = load_model(config, name, args.parallel)
    log = run_log(f"held_out_{name}")
    results = gen.write(groups, descriptions, {r["id"]: name for r in groups}, name, client, config, log,
                        step="held_out", workers=workers)
    save_pass(pass_path("A", "held_out", name), results)
    print(json.dumps(gen.summarize_log(log.path), indent=2, ensure_ascii=False))


def cmd_assemble(args, config):
    """AI records for every group whose outputs were all accepted."""
    for block in ("A", "B"):
        groups = originals(block)
        descriptions = load_pass(pass_path(block, "describe", config["describer"]))
        assignment = assignments(block, config)
        written = {}
        for name in config["generators"]:
            written.update({g: (name, o) for g, o in load_pass(pass_path(block, "write", name)).items() if o})
        rewrites = {}
        if block == "B":
            for name in config["generators"]:
                rewrites.update({g: o for g, o in load_pass(pass_path(block, "rewrite", name)).items() if o})
        held = load_pass(pass_path("A", "held_out", config["held_out"])) if block == "A" else {}
        # The held-out texts of run 1 were written from the descriptions of run 1's describer.
        held_descriptions = load_pass(pass_path("A", "describe", config.get("held_out_describer", config["describer"])))
        records, dropped = [], Counter()
        for r in groups:
            if r["id"] not in descriptions or not descriptions[r["id"]]:
                dropped["describe_failed"] += 1
                continue
            if r["id"] not in written:
                dropped["write_failed"] += 1
                continue
            name, out = written[r["id"]]
            if name != assignment[r["id"]]:
                raise ValueError(f"{r['id']}: written by {name}, assigned {assignment[r['id']]}")
            date = _date_of(out)
            if block == "B" and r["id"] not in rewrites:
                dropped["rewrite_failed"] += 1
                continue
            records.append(gen.ai_record(r, "topic", out, name, config, descriptions[r["id"]], "write", date))
            if block == "B":
                records.append(gen.ai_record(r, "mono_rewrite", rewrites[r["id"]], name, config, None, "rewrite",
                                             _date_of(rewrites[r["id"]])))
            if (block == "A" and r["split"] == "test" and r["condition"] == "cs" and held.get(r["id"])
                    and held_descriptions.get(r["id"])):
                records.append(gen.ai_record(r, "topic", held[r["id"]], config["held_out"], config,
                                             held_descriptions[r["id"]], "held_out", _date_of(held[r["id"]]),
                                             describer=config.get("held_out_describer")))
        problems = validate_records(records + groups, check_groups=True)
        if problems:
            raise SystemExit("\n".join(problems[:20]))
        for split in ("train", "dev", "test"):
            part = [x for x in records if x.get("split") == split]
            if part:
                write_jsonl(part, PROCESSED / f"ai_block_{block.lower()}_{split}.jsonl")
        print(f"Block {block}: {len(records)} AI records; groups without AI side: {dict(dropped)}")


def _date_of(output: dict) -> str:
    entry = json.loads((OUT / "cache" / output["cache_key"][:2] / f"{output['cache_key']}.json").read_text(encoding="utf-8"))
    return entry["time_utc"][:10]


def cmd_report(args, config):
    """Rates per step, block and model over every batch run (pilots left out), for the paper.

    For each (step, block, model): groups, requests, groups accepted, groups that failed
    all three attempts, and the rejections by reason. "refusal_rate" is the share of
    requests refused or answered empty; "collapse_rate" the share of code-switched
    requests answered without a single English word by the level rule (in Chinese
    only, or with names and acronyms only); "not_mono_rate" the share of Chinese-only
    requests answered with Latin letters.
    """
    import collections

    condition = {r["id"]: r["condition"] for block in ("A", "B") for r in originals(block)}
    per = collections.defaultdict(lambda: {"requests": collections.Counter(), "groups": set(), "accepted": set(),
                                           "reasons": collections.Counter()})
    for path in sorted((OUT / "logs").glob("*.jsonl")):
        if path.stem.endswith("_pilot"):
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            block = "B" if e["group_id"].startswith("calvillo") else "A"
            s = per[(e["step"], block, e["model"])]
            s["requests"]["mono" if e["step"] == "rewrite" else condition.get(e["group_id"], "unknown")] += 1
            s["groups"].add(e["group_id"])
            if e["reason"] is None:
                s["accepted"].add(e["group_id"])
            else:
                s["reasons"][e["reason"]] += 1
    table = {}
    for (step, block, model), s in sorted(per.items()):
        n = sum(s["requests"].values())
        reasons = dict(s["reasons"].most_common())
        entry = {
            "groups": len(s["groups"]), "requests": n, "accepted_groups": len(s["accepted"]),
            "failed_groups": len(s["groups"]) - len(s["accepted"]),
            "refusal_rate": round(reasons.get("refusal_or_empty", 0) / n, 4),
            "rejections": reasons,
        }
        if step != "describe":
            if s["requests"]["cs"]:
                entry["collapse_rate"] = round(reasons.get("collapse", 0) / s["requests"]["cs"], 4)
            if s["requests"]["mono"]:
                entry["not_mono_rate"] = round(reasons.get("not_mono", 0) / s["requests"]["mono"], 4)
        table[f"{step}/{block}/{model}"] = entry
    models = config["models"]
    gens = " and ".join(models[m]["display"] for m in config["generators"])
    held = models[config["held_out"]]["display"]
    out = {
        "table": table,
        "generator_list_tex": f"({gens} as the main generators, {held} held out; 4-bit GGUF files in llama.cpp)",
    }
    path = REPO_ROOT / "results" / "tables" / "generation_rates.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(table, indent=2, ensure_ascii=False))
    print(f"written to {path}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(gen.CONFIG_PATH))
    parser.add_argument("--parallel", type=int, default=4)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pilot")
    p.add_argument("--groups", type=int, default=30)
    p.add_argument("--mono", type=int, default=10)
    p.add_argument("--models", nargs="*")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--no-describe", action="store_true", help="reuse the describer's pilot descriptions")
    for name in ("describe", "write", "rewrite"):
        q = sub.add_parser(name)
        q.add_argument("--block", choices=("A", "B"), required=True)
        if name != "describe":
            q.add_argument("--model", required=True)
    sub.add_parser("held_out")
    sub.add_parser("assemble")
    sub.add_parser("report")
    sub.add_parser("pilot-summary")
    args = parser.parse_args(argv)
    config = gen.load_config(args.config)
    try:
        {"pilot": cmd_pilot, "describe": cmd_describe, "write": cmd_write, "rewrite": cmd_rewrite,
         "held_out": cmd_held_out, "assemble": cmd_assemble, "report": cmd_report,
         "pilot-summary": cmd_pilot_summary}[args.cmd](args, config)
    finally:
        if SERVER is not None:
            SERVER.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
