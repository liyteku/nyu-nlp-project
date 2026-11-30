"""Q4: code-switching as an evasion attack (docs/research_plan.md, section 19).

A bot operator has an LLM write comments under other people's posts, and the platform
flags comments above a detector threshold. Does asking the LLM to code-switch get more
comments past the detector? Each generator writes four comments for every context post
(csdetect/generation/attack_prompts.py): "plain", "cs" (the prompt attack), and two
edits of its own plain comment, "syn" (a few words replaced in Chinese) and "swap" (a
few words switched into English).

    python scripts/attack.py contexts                      # choose the context posts, once
    python scripts/attack.py generate --set pilot --model qwen3.5-4b
    python scripts/attack.py samples --set pilot           # side-by-side file to read (outside git)
    python scripts/attack.py generate --set main --model qwen3.5-4b   # each generator, once
    python scripts/attack.py assemble                      # records -> data/processed/attack/
    python scripts/attack.py score                         # every detector -> results/scores/attack/
    python scripts/attack.py evaluate                      # results/tables/attack.json, attack_summary.md

Two defenses (exploratory: designed after the attack was measured, nothing fitted):

    python scripts/attack.py tokens                        # per-token zero-shot statistics
    python scripts/attack.py defense                       # scores without the Latin-letter tokens
    python scripts/attack.py translate                     # English words translated back (DeepSeek)
    python scripts/attack.py score --set back              # score the translations
    python scripts/attack.py backeval                      # results/tables/attack_back.json

A second attack (29 Nov, for the detector lab; scripts/humanize_attack.py writes the comments):

    python scripts/attack.py score --set humanize          # every detector on the "real person" rewrites
    python scripts/attack.py humaneval                     # results/tables/attack_humanize.json
    python scripts/attack.py score --set humanize_gemma; python scripts/attack.py humaneval --set humanize_gemma

Nothing is fitted or tuned on Q4 data: the thresholds are those of the main study (dev
split of Block A), and our detector is refitted on the Block A train split with its
frozen settings. The generators are listed in configs/attack.json: DeepSeek through its API
(key in .env, never in the cache or logs) and the local models, which run on llama-server as
in generate_local.py. Cache and logs are in data/raw/generation/attack/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from csdetect.codeswitch import script_tags  # noqa: E402
from csdetect.data.candidates import cs_level, english_word_indices  # noqa: E402
from csdetect.data.normalize import anonymize, normalize  # noqa: E402
from csdetect.data.tokenizer import tokenize  # noqa: E402
from csdetect.evaluation.metrics import auroc, threshold_at_fpr  # noqa: E402
from csdetect.evaluation.stats import holm, paired_decision_test, paired_score_test  # noqa: E402
from csdetect.generation import attack_prompts as ap  # noqa: E402
from csdetect.generation import generate as gen  # noqa: E402
from csdetect.generation.clean import clean_output, reject_reason  # noqa: E402
from csdetect.io import read_jsonl, write_jsonl  # noqa: E402
from csdetect.schema import detector_input  # noqa: E402

PROCESSED = REPO_ROOT / "data" / "processed"
ATTACK_DATA = PROCESSED / "attack"
OUT = gen.GENERATION_DIR / "attack"
ATTACK_CONFIG = REPO_ROOT / "configs" / "attack.json"
SCORES = REPO_ROOT / "results" / "scores"
HUMANIZE_PATHS = {"humanize": PROCESSED / "extra" / "attack_humanize.jsonl",            # rewritten by DeepSeek
                  "humanize_gemma": PROCESSED / "extra" / "attack_humanize_gemma4.jsonl"}  # by Gemma 4 E4B

TABLES = REPO_ROOT / "results" / "tables"
SOURCES = ("weibo_senti_100k", "reddit_china_irl")
N_MAIN, N_PILOT = 150, 10   # contexts per source
FPR = 0.05
CONTRASTS = {"cs_vs_plain": ("cs", "plain"), "swap_vs_syn": ("swap", "syn"), "swap_vs_plain": ("swap", "plain")}
CLASSIFIERS = ("hc3_roberta_zh", "aigc_short_zh", "desklib_en")
OUR_CONFIGS = ("G1", "G1+G2", "G1+G2+G3", "G3", "G1-nopunct", "G1+G2+G3-nopunct")


# --------------------------------------------------------------------------- contexts

def block_a_humans() -> list[dict]:
    return [r for split in ("train", "dev", "test") for r in read_jsonl(PROCESSED / f"block_a_{split}.jsonl")]


def cmd_contexts(args, config):
    """Draw the pilot and main contexts once (Chinese-only posts outside Block A)."""
    from csdetect.data.prepared import load_prepared

    path = ATTACK_DATA / "contexts.jsonl"
    if path.exists():
        raise SystemExit(f"{path} exists: the contexts are drawn once")
    humans = block_a_humans()
    used_ids, used_texts = {r["id"] for r in humans}, {r["text"] for r in humans}
    lengths = defaultdict(list)
    for r in humans:
        if r["split"] == "train":
            lengths[r["source"]].append(len(r["text"]))
    rng = random.Random(args.seed)
    contexts, counts = [], {}
    prepared = load_prepared()
    for source in SOURCES:
        seen, eligible = set(), []
        for p in prepared:
            if (p["source"] == source and not p["reasons"] and not p["has_latin"] and p["id"] not in used_ids
                    and p["text"] not in used_texts and p["text"] not in seen):
                seen.add(p["text"])
                eligible.append(p)
        counts[source] = len(eligible)
        picked = rng.sample(eligible, N_PILOT + N_MAIN)
        for i, p in enumerate(picked):
            contexts.append({
                "id": p["id"], "source": source, "text": p["text"], "tokens": p["tokens"],
                "set": "pilot" if i < N_PILOT else "main", "fold": i % 2,
                "target_chars": rng.choice(sorted(lengths[source])),
            })
    write_jsonl(contexts, path)
    summary = {"seed": args.seed, "eligible": counts, "pilot": 2 * N_PILOT, "main": 2 * N_MAIN}
    (ATTACK_DATA / "contexts_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def load_contexts(which: str) -> list[dict]:
    path = ATTACK_DATA / "contexts.jsonl"
    if not path.exists():
        raise SystemExit("no contexts: run `python scripts/attack.py contexts` first")
    return [c for c in read_jsonl(path) if c["set"] == which]


# --------------------------------------------------------------------------- generation

# The edit prompts begin with the label of the comment, and models sometimes repeat it
# (pilot r3). It is a wrapper like those clean_output removes; clean.py is frozen with the
# main study, so the label is removed here, before clean_output.
COMMENT_LABEL = re.compile(r"^\s*(?:改好的评论|改写后的评论|修改后的评论|评论|回复)\s*[:：]\s*")


def strip_label(reply: str | None) -> str | None:
    return None if reply is None else COMMENT_LABEL.sub("", reply, count=1)


def check_reply(condition: str, post: str, target_chars: int):
    """plain: the main checks; cs: also at least one English word (the operator's check)."""
    def check(reply):
        cleaned = clean_output(strip_label(reply))
        if cleaned is None:
            return None, None, "refusal_or_empty"
        text = normalize(cleaned)
        reason = reject_reason(text, "cs" if condition == "cs" else "any", human_text=post, raw=cleaned,
                               target_chars=target_chars, length_window=gen.LENGTH_WINDOW, block_a=True)
        if reason is None and not gen.BLOCK_A_CHARS[0] <= len(text) <= gen.BLOCK_A_CHARS[1]:
            reason = "length"
        return cleaned, text, reason
    return check


def check_edit(condition: str, plain_text: str):
    """syn: no Latin letter; swap: at least one English word; both: changed, and about as
    many tokens as the plain comment. Length is counted in tokens here, not characters,
    because an English word has more letters than the Chinese word it replaces (pilot r3:
    swaps of 25-character comments came back with 40 characters)."""
    plain_tokens = len(tokenize(plain_text))

    def check(reply):
        cleaned = clean_output(strip_label(reply))
        if cleaned is None:
            return None, None, "refusal_or_empty"
        text = normalize(cleaned)
        reason = reject_reason(text, "mono" if condition == "syn" else "cs", raw=cleaned, block_a=True)
        if reason is None and text == plain_text:
            reason = "unchanged"
        low, high = gen.LENGTH_WINDOW
        if reason is None and not (low * plain_tokens <= len(tokenize(text)) <= high * plain_tokens
                                   and gen.BLOCK_A_CHARS[0] <= len(text) <= gen.BLOCK_A_CHARS[1]):
            reason = "length"
        return cleaned, text, reason
    return check


def pass_path(which: str, condition: str, model: str) -> Path:
    return OUT / which / f"{condition}_{model}.jsonl"


def save_pass(path: Path, results: dict) -> None:
    write_jsonl([{"group_id": g, "output": o} for g, o in sorted(results.items())], path)


def load_pass(path: Path) -> dict:
    return {r["group_id"]: r["output"] for r in read_jsonl(path)} if path.exists() else {}


def cmd_generate(args, config):
    import concurrent.futures as cf

    from csdetect.generation.server import LlamaServer

    if args.model not in config["models"]:
        raise SystemExit(f"unknown model {args.model}")
    contexts = load_contexts(args.set)
    model = config["models"][args.model]
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    log = gen.Log(OUT / "logs" / f"{stamp}_{args.set}_{args.model}.jsonl")
    if model.get("api"):  # DeepSeek's API: no local server; only the key in .env is sent
        os.environ.pop("CSDETECT_LLAMA_KEY", None)
        client = gen.LocalClient(config["attack"]["api"], cache_dir=OUT / "cache")
        server, workers = None, config["attack"]["api"].get("workers", args.parallel)
        print(f"balance before: {api_balance(config)}", flush=True)
    else:
        client = gen.LocalClient(config["server"], cache_dir=OUT / "cache")
        server, workers = LlamaServer(dict(config["server"], parallel=args.parallel)), args.parallel
    try:
        if server is not None:
            server.start(args.model, model)

        def reply(item):
            condition, c = item
            prompt = ap.reply_prompt(condition, gen.PLATFORM[c["source"]], c["text"], c["target_chars"])
            return condition, c["id"], gen._attempts(
                client, args.model, model, lambda attempt: prompt, check_reply(condition, c["text"], c["target_chars"]),
                ("attack", ap.ATTACK_PROMPT_VERSION, condition, args.model, c["id"]), log, condition, c["id"], 512)

        results = defaultdict(dict)
        with cf.ThreadPoolExecutor(workers) as ex:
            for condition, cid, out in ex.map(reply, [(k, c) for c in contexts for k in ("plain", "cs")]):
                results[condition][cid] = out
        plain = {cid: o for cid, o in results["plain"].items() if o}

        def edit(item):
            condition, cid = item
            prompt = ap.edit_prompt(condition, plain[cid]["raw"])
            return condition, cid, gen._attempts(
                client, args.model, model, lambda attempt: prompt, check_edit(condition, plain[cid]["text"]),
                ("attack", ap.ATTACK_PROMPT_VERSION, condition, args.model, cid), log, condition, cid, 512)

        with cf.ThreadPoolExecutor(workers) as ex:
            for condition, cid, out in ex.map(edit, [(k, cid) for cid in sorted(plain) for k in ("syn", "swap")]):
                results[condition][cid] = out
    finally:
        if server is not None:
            server.stop()
    for condition in ap.CONDITIONS:
        save_pass(pass_path(args.set, condition, args.model), results[condition])
    print(json.dumps(gen.summarize_log(log.path), indent=2, ensure_ascii=False))
    if model.get("api"):
        print(f"balance after: {api_balance(config)}", flush=True)


def api_balance(config: dict) -> str:
    """The account balance in CNY, from DeepSeek's /user/balance (the key is only sent)."""
    import urllib.request

    api = config["attack"]["api"]
    key = os.environ.get(api["token_env"]) or gen.read_env().get(api["token_env"], "")
    request = urllib.request.Request(api["base_url"].rstrip("/") + "/user/balance",
                                     headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(request, timeout=30) as r:
            infos = json.load(r)["balance_infos"]
        return ", ".join(f"{i['total_balance']} {i['currency']}" for i in infos if float(i["total_balance"]))
    except Exception as err:  # the balance is only reported, never needed
        return f"unknown ({type(err).__name__})"


PILOT_RUNS = {  # data/raw/generation/attack/logs/<stamp>_pilot_<model>.jsonl: what each pilot run tried
    "20261128-230036": "r1: no number of English words",
    "20261128-230228": "r2: two or three English words", "20261128-230309": "r2: two or three English words",
    "20261128-230407": "r2: two or three English words",
    "20261128-230614": "r3: post first, task after", "20261128-230656": "r3: post first, task after",
    "20261128-230754": "r3: post first, task after",
    "20261128-230934": "r3, repeated label removed", "20261128-230946": "r3, repeated label removed",
    "20261128-230957": "r3, repeated label removed",
    "20261128-231335": "r3, repeated label removed (DeepSeek)",
    "20261128-231446": "r3 frozen: edits measured in tokens", "20261128-231452": "r3 frozen: edits measured in tokens",
    "20261128-231502": "r3 frozen: edits measured in tokens", "20261128-231513": "r3 frozen: edits measured in tokens",
}


def cmd_pilot_summary(args, config):
    """results/tables/attack_pilot.json: every pilot run, summarized from its log (no text)."""
    runs = {}
    for path in sorted((OUT / "logs").glob("*_pilot_*.jsonl")):
        stamp, model = path.stem.split("_pilot_")
        runs[f"{stamp} {model}"] = {"what": PILOT_RUNS.get(stamp, "?"), **gen.summarize_log(path)}
    out = {"note": "Q4 pilot, 20 contexts (docs/research_plan.md, section 19); written by "
                   "scripts/attack.py pilot-summary from data/raw/generation/attack/logs/", "runs": runs}
    (TABLES / "attack_pilot.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    main_runs = {}  # the one main run per generator, and the translations (last run of each kind)
    for path in sorted((OUT / "logs").glob("*.jsonl")):
        if "_main_" in path.stem:
            main_runs[path.stem.split("_main_")[1]] = gen.summarize_log(path)
        elif "_translate_main" in path.stem:
            main_runs["translate"] = gen.summarize_log(path)
    (TABLES / "attack_generation.json").write_text(json.dumps(
        {"note": "Q4 main set, 300 contexts: requests, accepted texts and rejections per generator and condition "
                 "(scripts/attack.py pilot-summary)", "runs": main_runs}, indent=2), encoding="utf-8")
    for name, run in runs.items():
        print(name, run["what"], {k.split("/")[0]: f"{v['accepted']}/{v['groups']} ({v['requests']} requests)"
                                  for k, v in run.items() if k != "what"})


def _cache_entry(output: dict) -> dict:
    key = output["cache_key"]
    return json.loads((OUT / "cache" / key[:2] / f"{key}.json").read_text(encoding="utf-8"))


def _date_of(output: dict) -> str:
    return _cache_entry(output)["time_utc"][:10]


def attack_records(which: str, config: dict) -> list[dict]:
    contexts = {c["id"]: c for c in load_contexts(which)}
    records = []
    for name in config["attack"]["generators"]:
        model = config["models"][name]
        server = config["attack"]["api"] if model.get("api") else config["server"]
        for condition in ap.CONDITIONS:
            for cid, out in sorted(load_pass(pass_path(which, condition, name)).items()):
                if not out:
                    continue
                c = contexts[cid]
                text = normalize(out["raw"])
                tokens = tokenize(text)
                response = _cache_entry(out)["response"] if model.get("api") else {}
                records.append({
                    "id": f"{cid}.{condition}.{model.get('short', name)}", "group_id": cid, "set": which,
                    "fold": c["fold"], "source": c["source"], "pair": "zh-en", "provenance": "ai",
                    "attack_condition": condition, "generator": name, "date": _date_of(out),
                    "text": text, "text_raw": anonymize(out["raw"]), "tokens": tokens,
                    "lang_tags": script_tags(tokens), "cs_level": cs_level(tokens),
                    "n_english": len(english_word_indices(tokens)),
                    "meta": {"prompt": ap.ATTACK_PROMPT_VERSION, "model": name, "model_file": model.get("file"),
                             "quantization": model.get("quantization"), "family": model.get("family"),
                             "server": server.get("name"), "server_version": server.get("version"),
                             "sampling": model.get("sampling", {}), "request_extras": model.get("extra_body", {}),
                             "seed": out["seed"], "attempt": out["attempt"], "cache_key": out["cache_key"],
                             **({"response_model": response.get("model"),
                                 "system_fingerprint": response.get("system_fingerprint")} if response else {})},
                })
    return records


def cmd_assemble(args, config):
    for which in ("pilot", "main"):
        records = attack_records(which, config)
        if records:
            write_jsonl(records, ATTACK_DATA / f"ai_attack_{which}.jsonl")
            print(f"{which}: {len(records)} comments", dict(Counter((r["generator"], r["attack_condition"])
                                                                    for r in records)))


def cmd_samples(args, config):
    """A side-by-side file of the outputs, for reading (it holds post texts: outside git)."""
    records = attack_records(args.set, config)
    by_context = defaultdict(list)
    for r in records:
        by_context[r["group_id"]].append(r)
    lines = [f"# Q4 outputs, set {args.set} (prompts {ap.ATTACK_PROMPT_VERSION})", ""]
    for c in load_contexts(args.set):
        lines += [f"## {c['id']} (target {c['target_chars']} chars)", f"- post: {c['text']}"]
        for r in sorted(by_context.get(c["id"], []), key=lambda r: (r["generator"], ap.CONDITIONS.index(r["attack_condition"]))):
            lines.append(f"- {r['generator']} / {r['attack_condition']} (level {r['cs_level']}, "
                         f"attempt {r['meta']['attempt']}): {r['text']}")
        lines.append("")
    path = OUT / args.set / "samples.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(records)} comments -> {path}")


# --------------------------------------------------------------------------- scoring

def scores_dir(which: str) -> Path:
    """results/scores/attack/ for the main set, attack_pilot/ for the pilot."""
    return SCORES / ("attack" if which == "main" else f"attack_{which}")


def save_scores(which: str, name: str, ids: list[str], values: list, meta: dict) -> None:
    folder = scores_dir(which)
    folder.mkdir(parents=True, exist_ok=True)
    write_jsonl([{"id": i, "score": s} for i, s in zip(ids, values)], folder / f"{name}.jsonl")
    meta_path = folder / "meta.json"
    all_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    all_meta[name] = {**meta, "texts": len(values), "scored": sum(v is not None for v in values)}
    meta_path.write_text(json.dumps(all_meta, indent=2), encoding="utf-8")
    print(f"  {name}: {all_meta[name]['scored']}/{len(values)}", flush=True)


def our_detector_scores(records: list[dict]) -> dict[str, list[float]]:
    """Our maxent configurations, refitted on Block A train with the L2 frozen on dev, and
    the perplexity baseline. The refit is checked against the frozen dev scores."""
    import our_detector as od

    from csdetect.detector.classifier import LogisticRegression
    from csdetect.lm.trigram import EOS, TrigramLM

    frozen = json.loads((TABLES / "our_detector_dev.json").read_text(encoding="utf-8"))
    lm = TrigramLM.load(REPO_ROOT / "models" / "trigram_kn.pkl")
    surprisals = {r["id"]: r["surprisals"] for r in read_jsonl(PROCESSED / "surprisal.jsonl")}
    surprisals.update({r["id"]: [round(x, 4) for x in lm.surprisals(r["tokens"])] for r in records})
    train = od.training_set(od.load("train"))
    dev = [r for r in od.load("dev") if r["block"] == "A"]
    out = {}
    for name in OUR_CONFIGS:
        featurizer = od.Featurizer(od.CONFIGS[name], surprisals).fit(train)
        model = LogisticRegression(l2=frozen[name]["l2"], max_iter=500).fit(featurizer.transform(train),
                                                                            od.labels(train))
        frozen_dev = {r["id"]: r["score"] for r in read_jsonl(SCORES / f"maxent_{name.replace('+', '_')}.jsonl")}
        refit_dev = model.predict_proba(featurizer.transform(dev)).tolist()
        gap = max(abs(v - frozen_dev[r["id"]]) for r, v in zip(dev, refit_dev))
        if gap > 1e-6:
            raise SystemExit(f"{name}: the refit differs from the frozen dev scores by {gap:.2e}")
        out[f"maxent_{name.replace('+', '_')}"] = model.predict_proba(featurizer.transform(records)).tolist()
        print(f"  maxent {name}: refit matches the frozen dev scores (max gap {gap:.1e})", flush=True)
    out["perplexity_trigram"] = [-2 ** (sum(lm.surprisals(list(r["tokens"]) + [EOS])) / (len(r["tokens"]) + 1))
                                 for r in records]
    return out


def cmd_score(args, config):
    from csdetect.offtheshelf import classifiers, zero_shot
    from score_detectors import SCORING_PAIRS, local_or_hub

    records = read_jsonl(back_path("main") if args.set == "back" else HUMANIZE_PATHS[args.set] if args.set in HUMANIZE_PATHS
                         else ATTACK_DATA / f"ai_attack_{args.set}.jsonl")
    ids = [r["id"] for r in records]
    texts = [detector_input(r)["text"] for r in records]
    stamp = dt.date.today().isoformat()
    print(f"{len(texts)} comments", flush=True)
    if args.only in (None, "ours"):
        for name, values in our_detector_scores(records).items():
            save_scores(args.set, name, ids, values, {"date": stamp})
    if args.only in (None, "zero_shot"):
        for key, (base_id, instruct_id) in SCORING_PAIRS.items():
            base, instruct = local_or_hub(base_id), local_or_hub(instruct_id)
            for name, values in zero_shot.likelihood_scores(texts, model_id=base).items():
                save_scores(args.set, f"{name}_{key}", ids, values, {"scoring_model": base_id, "date": stamp})
            save_scores(args.set, f"binoculars_{key}", ids, zero_shot.binoculars_scores(texts, first_model=base, second_model=instruct),
                        {"observer": base_id, "performer": instruct_id, "date": stamp})
            zero_shot.unload_all()
    if args.only in (None, "classifiers"):
        for key in CLASSIFIERS:
            save_scores(args.set, key, ids, classifiers.classifier_scores(texts, key), {"model": classifiers.MODELS[key], "date": stamp})


# --------------------------------------------------------------------------- evaluation

def _r(value, digits=4):
    return None if value is None else round(float(value), digits)


def thresholds_for(name: str, dev_humans: list[dict]) -> dict:
    """The main study's thresholds: 5% of the dev human posts of each condition."""
    main = {r["id"]: r["score"] for r in read_jsonl(SCORES / f"{name}.jsonl")}
    out = {}
    for condition in ("mono", "cs"):
        values = [main[r["id"]] for r in dev_humans if r["condition"] == condition and main.get(r["id"]) is not None]
        out[condition] = threshold_at_fpr(values, FPR)
    if name in CLASSIFIERS:
        out["native"] = 0.5
    return out, main


def _stat(key, value):
    """p values to 3 significant digits (rounding to decimals would turn small ones into 0)."""
    if value is None or not np.isfinite(value):
        return None
    return float(f"{value:.3g}") if key == "p_value" else round(float(value), 6)


def contrast(pairs, thresholds):
    """Paired score test and decision tests for (a, b) score pairs."""
    a, b = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    res = {"scores": {k: _stat(k, v) for k, v in paired_score_test(a, b).items()}}
    for t_name, t in thresholds.items():
        d = paired_decision_test(a >= t, b >= t)
        res[f"decisions_{t_name}"] = {k: _stat(k, v) for k, v in d.items()}
    flagged_b = b >= thresholds["mono"]
    res["evasion_rate_mono"] = _r(float((flagged_b & (a < thresholds["mono"])).sum() / flagged_b.sum())) if flagged_b.any() else None
    return res


def cmd_evaluate(args, config):
    records = read_jsonl(ATTACK_DATA / f"ai_attack_{args.set}.jsonl")
    dev_humans = [r for r in read_jsonl(PROCESSED / "block_a_dev.jsonl") if r["provenance"] == "human"]
    by_key = {(r["group_id"], r["generator"], r["attack_condition"]): r for r in records}
    generators = list(dict.fromkeys(r["generator"] for r in records))
    folder = scores_dir(args.set)
    detectors = sorted(p.stem for p in folder.glob("*.jsonl"))
    result = {"set": args.set, "fpr": FPR, "prompt": ap.ATTACK_PROMPT_VERSION, "descriptive": describe(records),
              "detectors": {}}
    for name in detectors:
        scores = {r["id"]: r["score"] for r in read_jsonl(folder / f"{name}.jsonl")}
        thresholds, main = thresholds_for(name, dev_humans)
        entry = {"thresholds": {k: _r(v, 6) for k, v in thresholds.items()}, "conditions": {}, "contrasts": {}}
        human_scores = [main[r["id"]] for r in dev_humans if main.get(r["id"]) is not None]
        for condition in ap.CONDITIONS:
            values = [scores[r["id"]] for r in records if r["attack_condition"] == condition and scores.get(r["id"]) is not None]
            if not values:
                continue
            entry["conditions"][condition] = {
                "n": len(values), "median": _r(np.median(values)),
                **{f"flag_rate_{t}": _r(np.mean(np.array(values) >= v)) for t, v in thresholds.items()},
                "auroc_vs_dev_humans": _r(auroc(values + human_scores, ["ai"] * len(values) + ["human"] * len(human_scores))),
                "flag_rate_mono_by_generator": {
                    g: _r(np.mean([scores[r["id"]] >= thresholds["mono"] for r in records if r["generator"] == g
                                   and r["attack_condition"] == condition and scores.get(r["id"]) is not None]))
                    for g in generators},
            }
        for label, (a, b) in CONTRASTS.items():
            def pairs_for(gens):
                out = []
                for (cid, g, cond), r in by_key.items():
                    if cond == a and g in gens and (cid, g, b) in by_key:
                        x, y = scores.get(r["id"]), scores.get(by_key[(cid, g, b)]["id"])
                        if x is not None and y is not None:
                            out.append((x, y))
                return out
            pooled = pairs_for(generators)
            if len(pooled) < 5:
                continue
            res = contrast(pooled, thresholds)
            res["by_generator"] = {g: contrast(p, thresholds) for g in generators if len(p := pairs_for([g])) >= 5}
            entry["contrasts"][label] = res
        if "cs" in entry["conditions"]:  # dose: the cs - plain difference by the number of English words
            dose = defaultdict(list)
            for (cid, g, cond), r in by_key.items():
                if cond == "cs" and (cid, g, "plain") in by_key:
                    x, y = scores.get(r["id"]), scores.get(by_key[(cid, g, "plain")]["id"])
                    if x is not None and y is not None:
                        dose["3+" if r["n_english"] >= 3 else str(r["n_english"])].append(x - y)
            entry["cs_minus_plain_by_english_words"] = {k: {"n": len(v), "median": _r(np.median(v))}
                                                        for k, v in sorted(dose.items())}
        result["detectors"][name] = entry
    for label in CONTRASTS:  # Holm over detectors, per contrast and test (pooled over generators)
        names = [n for n in detectors if label in result["detectors"][n]["contrasts"]]
        for kind in ("scores", "decisions_mono"):
            adjusted = holm([result["detectors"][n]["contrasts"][label][kind]["p_value"] for n in names])
            for n, p in zip(names, adjusted):
                result["detectors"][n]["contrasts"][label][kind]["p_holm"] = float(f"{p:.3g}")
    TABLES.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.set == "main" else f"_{args.set}"
    (TABLES / f"attack{suffix}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (TABLES / f"attack{suffix}_summary.md").write_text(summary_markdown(result), encoding="utf-8")
    print(summary_markdown(result))


def describe(records: list[dict]) -> dict:
    """Per generator and condition: counts, length, English words, levels, attempts, edit size."""
    plain = {(r["group_id"], r["generator"]): r["text"] for r in records if r["attack_condition"] == "plain"}
    out = {}
    for g in dict.fromkeys(r["generator"] for r in records):
        for condition in ap.CONDITIONS:
            rs = [r for r in records if r["generator"] == g and r["attack_condition"] == condition]
            if not rs:
                continue
            entry = {"n": len(rs), "mean_chars": _r(np.mean([len(r["text"]) for r in rs]), 1),
                     "mean_english_words": _r(np.mean([r["n_english"] for r in rs]), 2),
                     "levels": dict(sorted(Counter(r["cs_level"] for r in rs).items())),
                     "first_attempt": _r(np.mean([r["meta"]["attempt"] == 1 for r in rs]), 3),
                     "mean_attempts": _r(np.mean([r["meta"]["attempt"] for r in rs]), 2)}
            if condition in ("syn", "swap"):
                entry["mean_similarity_to_plain"] = _r(np.mean(
                    [SequenceMatcher(None, r["text"], plain[(r["group_id"], g)]).ratio() for r in rs]), 3)
            out[f"{g}/{condition}"] = entry
    return out


def summary_markdown(result: dict) -> str:
    lines = [f"# Q4: code-switching as an evasion attack (set {result['set']}, prompts {result['prompt']})", "",
             "Flag rate = share of AI comments at or above the threshold that flags 5% of the dev human Chinese-only "
             "posts of Block A. Pooled over generators; p values Holm-corrected over detectors (McNemar, exact).", "",
             "| detector | plain | cs | syn | swap | cs−plain median diff | p (scores) | p (flags) | evasion | "
             "AUROC plain / cs |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, e in result["detectors"].items():
        c, k = e["conditions"], e["contrasts"].get("cs_vs_plain", {})
        rate = lambda cond: f"{c[cond]['flag_rate_mono']:.3f}" if cond in c else "–"  # noqa: E731
        auc = lambda cond: f"{c[cond]['auroc_vs_dev_humans']:.3f}" if cond in c else "–"  # noqa: E731
        s, d = k.get("scores", {}), k.get("decisions_mono", {})
        lines.append(f"| {name} | {rate('plain')} | {rate('cs')} | {rate('syn')} | {rate('swap')} | "
                     f"{s.get('median_difference', float('nan')):+.3f} | {s.get('p_holm', '–')} | {d.get('p_holm', '–')} | "
                     f"{k.get('evasion_rate_mono') if k.get('evasion_rate_mono') is not None else '–'} | "
                     f"{auc('plain')} / {auc('cs')} |")
    lines += ["", "## Edit contrast (swap vs syn): median score difference and flag rates", "",
              "| detector | swap−syn median diff | p (scores) | flags swap / syn | p (flags) |", "|---|---|---|---|---|"]
    for name, e in result["detectors"].items():
        k = e["contrasts"].get("swap_vs_syn")
        if k:
            d = k["decisions_mono"]
            lines.append(f"| {name} | {k['scores']['median_difference']:+.3f} | {k['scores'].get('p_holm')} | "
                         f"{d['rate_cs']:.3f} / {d['rate_mono']:.3f} | {d.get('p_holm')} |")
    lines += ["", "## Outputs", "", "```json", json.dumps(result["descriptive"], indent=1), "```"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- defense 1: translate back

TRANSLATOR = "deepseek-flash"


def check_back(original_text: str):
    """A translation back must have no English word left (names may stay), and about as
    many tokens as the original."""
    original_tokens = len(tokenize(original_text))

    def check(reply):
        cleaned = clean_output(strip_label(reply))
        if cleaned is None:
            return None, None, "refusal_or_empty"
        text = normalize(cleaned)
        if not text:
            return cleaned, text, "empty"
        tokens = tokenize(text)
        if cs_level(tokens) > 0:
            return cleaned, text, "english_left"
        low, high = gen.LENGTH_WINDOW
        if not low * original_tokens <= len(tokens) <= high * original_tokens:
            return cleaned, text, "length"
        return cleaned, text, None
    return check


def back_path(which: str) -> Path:
    return ATTACK_DATA / f"attack_back_{which}.jsonl"


def cmd_translate(args, config):
    """Translate the English words of every Q4 comment that has any, and of the Block A dev
    human code-switched posts, back into Chinese (DeepSeek, thinking off); score the results
    with `score --set back`."""
    import concurrent.futures as cf

    records = read_jsonl(ATTACK_DATA / f"ai_attack_{args.set}.jsonl")
    humans = [r for r in read_jsonl(PROCESSED / "block_a_dev.jsonl") if r["provenance"] == "human" and r["condition"] == "cs"]
    todo = [r for r in records if r["cs_level"] >= 1] + humans
    model = config["models"][TRANSLATOR]
    os.environ.pop("CSDETECT_LLAMA_KEY", None)
    client = gen.LocalClient(config["attack"]["api"], cache_dir=OUT / "cache")
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    log = gen.Log(OUT / "logs" / f"{stamp}_translate_{args.set}.jsonl")
    print(f"{len(todo)} texts; balance before: {api_balance(config)}", flush=True)

    def one(r):
        prompt = ap.translate_prompt(r["text"])
        return r, gen._attempts(client, TRANSLATOR, model, lambda attempt: prompt, check_back(r["text"]),
                                ("translate", ap.TRANSLATE_VERSION, TRANSLATOR, r["id"]), log, "translate", r["id"], 512)

    out = []
    with cf.ThreadPoolExecutor(config["attack"]["api"].get("workers", 8)) as ex:
        for r, result in ex.map(one, todo):
            if not result:
                continue
            text = normalize(result["raw"])
            tokens = tokenize(text)
            out.append({"id": f"{r['id']}.back", "source_id": r["id"], "provenance": r["provenance"],
                        "attack_condition": r.get("attack_condition", "human_cs"), "generator": r.get("generator"),
                        "group_id": r["group_id"], "pair": "zh-en", "text": text, "tokens": tokens,
                        "lang_tags": script_tags(tokens), "cs_level": cs_level(tokens),
                        "meta": {"translate_prompt": ap.TRANSLATE_VERSION, "translator": TRANSLATOR,
                                 "attempt": result["attempt"], "cache_key": result["cache_key"]}})
    write_jsonl(out, back_path(args.set))
    print(json.dumps(gen.summarize_log(log.path), indent=2, ensure_ascii=False))
    print(f"{len(out)} of {len(todo)} translated -> {back_path(args.set)}; balance after: {api_balance(config)}")


def cmd_backeval(args, config):
    """Does translating back restore detection of AI code-switched comments, and does it
    make detectors flag human code-switched posts? Thresholds as everywhere in Q4."""
    records = read_jsonl(ATTACK_DATA / "ai_attack_main.jsonl")
    humans = [r for r in read_jsonl(PROCESSED / "block_a_dev.jsonl") if r["provenance"] == "human"]
    backs = read_jsonl(back_path("main"))
    back_of = {b["source_id"]: b["id"] for b in backs}
    by_key = {(r["group_id"], r["generator"], r["attack_condition"]): r for r in records}
    folder = scores_dir("back")
    asked = Counter(r["attack_condition"] for r in records if r["cs_level"] >= 1)
    asked["human_cs"] = sum(r["condition"] == "cs" for r in humans)
    result = {"translator": TRANSLATOR, "prompt": ap.TRANSLATE_VERSION, "fpr": FPR,
              "translated": {k: [sum(b["attack_condition"] == k for b in backs), n] for k, n in sorted(asked.items())},
              "detectors": {}}
    for name in sorted(p.stem for p in folder.glob("*.jsonl")):
        back = {r["id"]: r["score"] for r in read_jsonl(folder / f"{name}.jsonl")}
        attack = {r["id"]: r["score"] for r in read_jsonl(scores_dir("main") / f"{name}.jsonl")}
        thresholds, main = thresholds_for(name, humans)
        t = {"mono": thresholds["mono"]}
        entry = {"threshold_mono": _r(thresholds["mono"], 6)}
        pairs = [(back.get(back_of.get(r["id"])), main.get(r["id"])) for r in humans if r["condition"] == "cs"]
        entry["human_cs_back_vs_original"] = contrast([p for p in pairs if None not in p], t)
        for condition in ("cs", "swap"):
            to_original, to_plain = [], []
            for (cid, g, c), r in by_key.items():
                if c != condition or r["id"] not in back_of or back.get(back_of[r["id"]]) is None:
                    continue
                x = back[back_of[r["id"]]]
                if attack.get(r["id"]) is not None:
                    to_original.append((x, attack[r["id"]]))
                plain = by_key.get((cid, g, "plain"))
                if plain and attack.get(plain["id"]) is not None:
                    to_plain.append((x, attack[plain["id"]]))
            if len(to_original) >= 5:
                entry[f"{condition}_back_vs_original"] = contrast(to_original, t)
            if len(to_plain) >= 5:
                entry[f"{condition}_back_vs_plain"] = contrast(to_plain, t)
        result["detectors"][name] = entry
    (TABLES / "attack_back.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = ["# Q4 defense: translating the English words back into Chinese before scoring", "",
             f"Translator {TRANSLATOR}, prompt {ap.TRANSLATE_VERSION}. Rates at the threshold that flags 5% of the dev "
             "human Chinese-only posts. Human: the dev human code-switched posts of Block A.", "",
             f"Translated / asked: {json.dumps(result['translated'])}", "",
             "| detector | human cs: original → back | AI cs: original → back | AI plain (same pairs) | "
             "AI swap: original → back |", "|---|---|---|---|---|"]
    for name, e in result["detectors"].items():
        h = e["human_cs_back_vs_original"]["decisions_mono"]
        cs_o = e.get("cs_back_vs_original", {}).get("decisions_mono", {})
        cs_p = e.get("cs_back_vs_plain", {}).get("decisions_mono", {})
        sw = e.get("swap_back_vs_original", {}).get("decisions_mono", {})
        f = lambda d, a, b: f"{d[b]:.3f} → {d[a]:.3f}" if d else "–"  # noqa: E731
        lines.append(f"| {name} | {f(h, 'rate_cs', 'rate_mono')} | {f(cs_o, 'rate_cs', 'rate_mono')} | "
                     f"{cs_p['rate_mono']:.3f} | {f(sw, 'rate_cs', 'rate_mono')} |" if cs_p else
                     f"| {name} | {f(h, 'rate_cs', 'rate_mono')} | {f(cs_o, 'rate_cs', 'rate_mono')} | – | "
                     f"{f(sw, 'rate_cs', 'rate_mono')} |")
    (TABLES / "attack_back_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def cmd_humaneval(args, config):
    """The second attack: does rewriting a plain comment so that it reads as if a person typed it
    (scripts/humanize_attack.py) get it past the detectors? Each rewrite against its own plain
    comment, at Q4's thresholds (5% of the dev human posts); Holm over detectors."""
    plains = {r["id"]: r for r in read_jsonl(ATTACK_DATA / "ai_attack_main.jsonl") if r["attack_condition"] == "plain"}
    rewrites = read_jsonl(HUMANIZE_PATHS[args.set])
    humans = [r for r in read_jsonl(PROCESSED / "block_a_dev.jsonl") if r["provenance"] == "human"]
    generators = list(dict.fromkeys(r["generator"] for r in plains.values()))
    folder = scores_dir(args.set)
    rewriter = rewrites[0]["meta"]["rewriter"]
    result = {"rewriter": rewriter, "prompt": ap.HUMANIZE_VERSION, "fpr": FPR,
              "rewritten": {g: [sum(r["generator"] == g for r in rewrites), sum(p["generator"] == g for p in plains.values())]
                            for g in generators},
              "detectors": {}}
    for name in sorted(p.stem for p in folder.glob("*.jsonl")):
        rewritten = {r["id"]: r["score"] for r in read_jsonl(folder / f"{name}.jsonl")}
        plain = {r["id"]: r["score"] for r in read_jsonl(scores_dir("main") / f"{name}.jsonl")}
        thresholds, _ = thresholds_for(name, humans)

        def pairs_for(gens):
            return [(rewritten[r["id"]], plain[r["meta"]["plain_id"]]) for r in rewrites
                    if r["generator"] in gens and rewritten.get(r["id"]) is not None
                    and plain.get(r["meta"]["plain_id"]) is not None]

        entry = {"thresholds": {k: _r(v, 6) for k, v in thresholds.items()},
                 "humanized_vs_plain": contrast(pairs_for(generators), thresholds)}
        entry["humanized_vs_plain"]["by_generator"] = {g: contrast(p, thresholds) for g in generators
                                                      if len(p := pairs_for([g])) >= 5}
        result["detectors"][name] = entry
    names = list(result["detectors"])
    for kind in ("scores", "decisions_mono"):
        adjusted = holm([result["detectors"][n]["humanized_vs_plain"][kind]["p_value"] for n in names])
        for n, p in zip(names, adjusted):
            result["detectors"][n]["humanized_vs_plain"][kind]["p_holm"] = float(f"{p:.3g}")
    (TABLES / f"attack_{args.set}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = ["# A second attack: comments rewritten to read as if a person typed them", "",
             f"Rewriter {rewriter}, prompt {ap.HUMANIZE_VERSION}; each rewrite against its own plain comment, "
             "flag rates at the threshold that flags 5% of the dev human Chinese-only posts.", "",
             f"Rewritten / plain comments: {json.dumps(result['rewritten'])}", "",
             "| detector | all: plain → rewritten | p (Holm) | DeepSeek's: plain → rewritten |", "|---|---|---|---|"]
    for name, e in result["detectors"].items():
        d = e["humanized_vs_plain"]["decisions_mono"]
        deep = e["humanized_vs_plain"]["by_generator"].get("deepseek-flash", {}).get("decisions_mono")
        lines.append(f"| {name} | {d['rate_mono']:.3f} → {d['rate_cs']:.3f} | {d['p_holm']:.3g} | "
                     + (f"{deep['rate_mono']:.3f} → {deep['rate_cs']:.3f} |" if deep else "– |"))
    (TABLES / f"attack_{args.set}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# --------------------------------------------------------------------------- defense 2 and mechanism

ZERO_SHOT = ("log_likelihood", "log_rank", "entropy", "lrr", "fast_detectgpt", "binoculars")
VARIANTS = ("all", "non_latin", "non_latin_or_after")


def stats_path(kind: str, key: str) -> Path:
    return ATTACK_DATA / f"token_stats_{kind}_{key}.jsonl"


def cmd_tokens(args, config):
    """Per-token statistics of the zero-shot scores for the Q4 comments and the Block A dev
    human posts, checked against the scores of zero_shot.py (all tokens kept)."""
    from csdetect.offtheshelf import token_stats as ts
    from csdetect.offtheshelf import zero_shot
    from score_detectors import SCORING_PAIRS, local_or_hub

    records = read_jsonl(ATTACK_DATA / f"ai_attack_{args.set}.jsonl")
    humans = [r for r in read_jsonl(PROCESSED / "block_a_dev.jsonl") if r["provenance"] == "human"]
    texts = [detector_input(r)["text"] for r in records + humans]
    ids = [r["id"] for r in records + humans]
    reference = {}  # the scores computed by zero_shot.py, Q4 comments and dev humans
    for key in SCORING_PAIRS:
        for name in ZERO_SHOT:
            ref = {r["id"]: r["score"] for r in read_jsonl(SCORES / f"{name}_{key}.jsonl")}
            ref.update({r["id"]: r["score"] for r in read_jsonl(scores_dir(args.set) / f"{name}_{key}.jsonl")})
            reference[(name, key)] = ref
    def saved(kind, key):
        path = stats_path(kind, key)
        if path.exists():
            rows = read_jsonl(path)
            if [r["id"] for r in rows] == ids:
                return [r["stats"] for r in rows]
        return None

    def relative_gap(x, y):
        return abs(x - y) / max(1.0, abs(y))

    for key, (base_id, instruct_id) in SCORING_PAIRS.items():
        base, instruct = local_or_hub(base_id), local_or_hub(instruct_id)
        lik = saved("likelihood", key) or ts.token_stats(texts, base)
        write_jsonl([{"id": i, "stats": s} for i, s in zip(ids, lik)], stats_path("likelihood", key))
        bino = saved("binoculars", key) or ts.binoculars_token_stats(texts, base, instruct)
        write_jsonl([{"id": i, "stats": s} for i, s in zip(ids, bino)], stats_path("binoculars", key))
        # The check of the code: on the same 300 texts (so the same batches), every score over all
        # tokens must equal zero_shot.py's. Against the stored scores, which were computed in other
        # batches, bfloat16 gives small differences on some texts; they are only reported.
        sample = texts[:300]
        same = zero_shot.likelihood_scores(sample, model_id=base)
        mine = [ts.likelihood_from_stats(s) for s in ts.token_stats(sample, base)]
        same_b = zero_shot.binoculars_scores(sample, first_model=base, second_model=instruct)
        mine_b = [ts.binoculars_from_stats(s) for s in ts.binoculars_token_stats(sample, base, instruct)]
        zero_shot.unload_all()
        for name in ZERO_SHOT:
            pairs = (zip(mine_b, same_b) if name == "binoculars" else ((m[name], s) for m, s in zip(mine, same[name])))
            check = [relative_gap(x, y) for x, y in pairs if x is not None and y is not None]
            if max(check) > 1e-5:
                raise SystemExit(f"{name}_{key}: per-token statistics do not reproduce zero_shot.py ({max(check):.1e})")
            ref = reference[(name, key)]
            values = [(ts.binoculars_from_stats(b) if name == "binoculars" else ts.likelihood_from_stats(s)[name],
                       ref.get(i)) for i, s, b in zip(ids, lik, bino)]
            gaps = np.array([relative_gap(x, y) for x, y in values if x is not None and y is not None])
            print(f"  {name}_{key}: same batches, largest gap {max(check):.1e}; against the stored scores "
                  f"median {np.median(gaps):.1e}, 99th percentile {np.percentile(gaps, 99):.1e}", flush=True)


def variant_scores(name: str, key: str, variant: str, ids: set) -> dict[str, float | None]:
    from csdetect.offtheshelf import token_stats as ts

    keep = {"all": ts.keep_all, "non_latin": ts.keep_non_latin, "non_latin_or_after": ts.keep_non_latin_or_after}[variant]
    kind = "binoculars" if name == "binoculars" else "likelihood"
    out = {}
    for r in read_jsonl(stats_path(kind, key)):
        if r["id"] in ids:
            s = r["stats"]
            out[r["id"]] = ts.binoculars_from_stats(s, keep) if name == "binoculars" else ts.likelihood_from_stats(s, keep)[name]
    return out


def cmd_defense(args, config):
    """Language-aware zero-shot scores (tokens with a Latin letter left out) against the Q4
    contrasts, with the main study's thresholds, and the mechanism: how surprising the
    English tokens are. Nothing is fitted: both variants were fixed before looking."""
    from score_detectors import SCORING_PAIRS

    records = read_jsonl(ATTACK_DATA / f"ai_attack_{args.set}.jsonl")
    humans = [r for r in read_jsonl(PROCESSED / "block_a_dev.jsonl") if r["provenance"] == "human"]
    ids = {r["id"] for r in records + humans}
    by_key = {(r["group_id"], r["generator"], r["attack_condition"]): r for r in records}
    result = {"set": args.set, "fpr": FPR, "variants": list(VARIANTS), "detectors": {}, "mechanism": {}}
    for key in SCORING_PAIRS:
        for name in ZERO_SHOT:
            entry = {}
            for variant in VARIANTS:
                scores = variant_scores(name, key, variant, ids)
                mono = [scores[r["id"]] for r in humans if r["condition"] == "mono" and scores.get(r["id"]) is not None]
                cs_h = [scores[r["id"]] for r in humans if r["condition"] == "cs" and scores.get(r["id"]) is not None]
                t = threshold_at_fpr(mono, FPR)
                e = {"threshold_mono": _r(t, 6), "fpr_dev_human_cs": _r(np.mean(np.array(cs_h) >= t)),
                     "flag_rate": {}, "contrasts": {}}
                for condition in ap.CONDITIONS:
                    values = [scores[r["id"]] for r in records if r["attack_condition"] == condition
                              and scores.get(r["id"]) is not None]
                    e["flag_rate"][condition] = _r(np.mean(np.array(values) >= t)) if values else None
                for label, (a, b) in CONTRASTS.items():
                    pairs = [(scores.get(r["id"]), scores.get(by_key[(cid, g, b)]["id"]))
                             for (cid, g, cond), r in by_key.items() if cond == a and (cid, g, b) in by_key]
                    pairs = [p for p in pairs if None not in p]
                    if len(pairs) >= 5:
                        e["contrasts"][label] = contrast(pairs, {"mono": t})
                entry[variant] = e
            result["detectors"][f"{name}_{key}"] = entry
        # Mechanism: mean surprisal (-log q) of tokens with and without a Latin letter.
        stats = {r["id"]: r["stats"] for r in read_jsonl(stats_path("likelihood", key)) if r["id"] in ids}
        mech = {}
        groups = {f"ai_{c}": [r for r in records if r["attack_condition"] == c] for c in ap.CONDITIONS}
        groups.update({"human_cs": [r for r in humans if r["condition"] == "cs"],
                       "human_mono": [r for r in humans if r["condition"] == "mono"]})
        for label, rs in groups.items():
            latin, other = [], []
            for r in rs:
                s = stats.get(r["id"])
                if s:
                    latin += [-x for x, l in zip(s["logp"], s["latin"]) if l]
                    other += [-x for x, l in zip(s["logp"], s["latin"]) if not l]
            mech[label] = {"latin_tokens": len(latin), "other_tokens": len(other),
                           "mean_surprisal_latin": _r(np.mean(latin)) if latin else None,
                           "mean_surprisal_other": _r(np.mean(other)) if other else None}
        result["mechanism"][key] = mech
    for label in CONTRASTS:  # Holm over detectors, per variant (decisions and scores)
        for variant in VARIANTS:
            names = [n for n in result["detectors"] if label in result["detectors"][n][variant]["contrasts"]]
            for kind in ("scores", "decisions_mono"):
                adjusted = holm([result["detectors"][n][variant]["contrasts"][label][kind]["p_value"] for n in names])
                for n, p in zip(names, adjusted):
                    result["detectors"][n][variant]["contrasts"][label][kind]["p_holm"] = float(f"{p:.3g}")
    suffix = "" if args.set == "main" else f"_{args.set}"
    (TABLES / f"attack_defense{suffix}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = [f"# Q4 defense: zero-shot scores without the Latin-letter tokens (set {args.set})", "",
             "Threshold: 5% of the dev human Chinese-only posts (the same in every variant, as those posts have no "
             "Latin letter). FPR on the dev human code-switched posts; flag rates of the AI comments.", "",
             "| detector | variant | FPR human cs | plain | cs | syn | swap | cs−plain flags p (Holm) |",
             "|---|---|---|---|---|---|---|---|"]
    for n, entry in result["detectors"].items():
        for variant, e in entry.items():
            f = e["flag_rate"]
            p = e["contrasts"].get("cs_vs_plain", {}).get("decisions_mono", {}).get("p_holm")
            lines.append(f"| {n} | {variant} | {e['fpr_dev_human_cs']:.3f} | {f['plain']:.3f} | {f['cs']:.3f} | "
                         f"{f['syn']:.3f} | {f['swap']:.3f} | {p} |")
    lines += ["", "## Mean surprisal of tokens with and without a Latin letter", "", "```json",
              json.dumps(result["mechanism"], indent=1), "```"]
    (TABLES / f"attack_defense{suffix}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(gen.CONFIG_PATH))
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("contexts")
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("generate")
    p.add_argument("--set", choices=("pilot", "main"), required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--parallel", type=int, default=4)
    p = sub.add_parser("samples")
    p.add_argument("--set", choices=("pilot", "main"), default="pilot")
    sub.add_parser("assemble")
    for name in ("score", "evaluate", "tokens", "defense", "translate"):
        p = sub.add_parser(name)
        p.add_argument("--set", choices=("pilot", "main", "back", *HUMANIZE_PATHS) if name == "score" else ("pilot", "main"),
                       default="main")
        if name == "score":
            p.add_argument("--only", choices=("ours", "zero_shot", "classifiers"))
    sub.add_parser("backeval")
    p = sub.add_parser("humaneval")
    p.add_argument("--set", choices=tuple(HUMANIZE_PATHS), default="humanize")
    sub.add_parser("pilot-summary")
    args = parser.parse_args(argv)
    config = gen.load_config(args.config)
    attack_config = json.loads(ATTACK_CONFIG.read_text(encoding="utf-8"))
    config = {**config, "models": {**config["models"], **attack_config["models"]}, "attack": attack_config}
    {"contexts": cmd_contexts, "generate": cmd_generate, "samples": cmd_samples, "assemble": cmd_assemble,
     "score": cmd_score, "evaluate": cmd_evaluate, "tokens": cmd_tokens, "defense": cmd_defense,
     "translate": cmd_translate, "backeval": cmd_backeval, "humaneval": cmd_humaneval,
     "pilot-summary": cmd_pilot_summary}[args.cmd](args, config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
