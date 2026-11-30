"""Generate the AI texts with local open models (owner: James; docs/research_plan.md, section 6).

In run 1 the models ran on our own GPU behind an OpenAI-compatible server (LM
Studio or llama.cpp's ``llama-server``), so no human post left the computer;
from run 2 on, the same client sends the requests to DeepSeek's API, and in v2
to OpenRouter (scripts/v2_generate.py). The models, the server and the sampling
settings are listed in ``configs/generation.json``.

A 6 GB GPU holds one model at a time, so generation runs in passes, one
model per pass:

1. ``describe``: one fixed describer model writes a one-sentence Chinese
   description of every human post (DESCRIBE). A description must contain
   no Latin letter, so the writer cannot copy the human's English words.
2. ``write``: each group's assigned generator writes a new post from the
   description (WRITE_CS or WRITE_MONO), with the human post's length in
   characters and its number of English words as targets.
3. ``rewrite`` (Block B): the same generator rewrites its own code-switched
   sentence in Chinese only (MONO_REWRITE).
4. ``held_out``: a model of a third family writes one extra ``topic`` text
   for every code-switched group in the Block A test split.

Every reply is cleaned and checked (``csdetect.generation.clean``); a
rejected output is generated again with a new seed, at most
``MAX_ATTEMPTS`` times. If an output still fails, the group's AI side is
dropped (Block A: the whole group; Block B: only its AI pair, because the
human pairs stand on their own). Outputs are never edited.

Every request and reply is cached in data/raw/generation/cache/ under the
hash of the request, so a run can stop and resume, and every attempt is
logged with its rejection reason. The refusal and one-language rates per
model are results we report.
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import os
import random
import threading
import time
import http.client
import urllib.error
import urllib.request
from difflib import SequenceMatcher
from collections import defaultdict
from pathlib import Path
from typing import Callable, Sequence

from csdetect.codeswitch import script_tags
from csdetect.data.candidates import english_word_indices
from csdetect.data.normalize import anonymize, normalize
from csdetect.data.tokenizer import tokenize
from csdetect.generation import prompts
from csdetect.generation.clean import clean_output, reject_reason

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "generation.json"
GENERATION_DIR = REPO_ROOT / "data" / "raw" / "generation"
MAX_ATTEMPTS = 3

PLATFORM = {"weibo_senti_100k": "微博", "reddit_china_irl": "Reddit 的中文社区", "calvillo2020": "美国大学的中国留学生论坛"}
BLOCK_A_CHARS = (15, 200)


# --------------------------------------------------------------------------- config and client

def load_config(path: str | Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_env(path: Path = REPO_ROOT / ".env") -> dict[str, str]:
    """KEY=value lines of the local .env file (git-ignored)."""
    values = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
    return values


class LocalClient:
    """A small client for the OpenAI chat-completions API of a local server,
    with an on-disk cache of every request and reply."""

    def __init__(self, server: dict, cache_dir: Path = GENERATION_DIR / "cache", timeout: int = 600):
        self.base_url = server["base_url"].rstrip("/")
        self.token_env = server.get("token_env") or "LM_API_TOKEN"
        self.token = os.environ.get(self.token_env, "") or read_env().get(self.token_env, "")
        self.cache_dir = cache_dir
        self.timeout = timeout
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def request(self, model: dict, prompt: str, seed: int, max_tokens: int = 512) -> dict:
        """Send one chat request (or read it from the cache); return the cache entry."""
        body = {
            "model": model["api_model"],
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "seed": seed,
            **model.get("sampling", {}),
            **model.get("extra_body", {}),
        }
        key = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        path = self.cache_dir / key[:2] / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get("CSDETECT_LLAMA_KEY") or self.token  # llama-server's per-run key, else a token
        if api_key:  # never stored: only the request hash goes into the cache and the logs
            headers["Authorization"] = f"Bearer {api_key}"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        for attempt in range(5):
            try:
                started = time.time()
                req = urllib.request.Request(f"{self.base_url}/chat/completions", data=data, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    response = json.load(r)
                break
            except urllib.error.HTTPError as err:
                if err.code in (401, 403):
                    raise RuntimeError(
                        f"the server refused the request: put the API token in .env as {self.token_env}=..."
                    ) from err
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError):  # also cut-off replies
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        entry = {
            "key": key, "request": body, "response": response,
            "seconds": round(time.time() - started, 3),
            "time_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return entry


def reply_text(entry: dict) -> str | None:
    """The message content of a cached reply (the reasoning part, if the
    server separates it, is not part of the post)."""
    try:
        message = entry["response"]["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return None
    return message.get("content")


# --------------------------------------------------------------------------- assignment

def assign_generators(originals: Sequence[dict], generators: Sequence[str], seed: int = 0) -> dict[str, str]:
    """Give each group one generator, so that each generator gets an equal
    share of every (block, split, source, condition) stratum."""
    strata: dict[tuple, list[str]] = defaultdict(list)
    for r in originals:
        strata[(r["block"], r.get("split"), r["source"], r["condition"])].append(r["id"])
    assignment = {}
    for stratum, ids in sorted(strata.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        ids = sorted(ids)
        rng = random.Random(f"{seed}/{'/'.join(str(x) for x in stratum)}")
        rng.shuffle(ids)
        offset = rng.randrange(len(generators))
        for i, group_id in enumerate(ids):
            assignment[group_id] = generators[(i + offset) % len(generators)]
    return assignment


def request_seed(*parts) -> int:
    """A reproducible seed for one request: the same parts give the same seed."""
    return int(hashlib.sha256("/".join(str(p) for p in parts).encode()).hexdigest()[:8], 16) % (2**31 - 1)


# --------------------------------------------------------------------------- the passes

class Log:
    """Every attempt, as JSON lines in one file per run (thread-safe)."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, **entry) -> None:
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _attempts(
    client: LocalClient, model_name: str, model: dict, prompt_for: Callable[[int], str],
    check: Callable[[str | None], tuple[str | None, str | None, str | None]],
    seed_parts: tuple, log: Log, step: str, group_id: str, max_tokens: int,
) -> dict | None:
    """Up to MAX_ATTEMPTS requests; return the first accepted output."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        seed = request_seed(*seed_parts, attempt)
        entry = client.request(model, prompt_for(attempt), seed=seed, max_tokens=max_tokens)
        reply = reply_text(entry)
        cleaned, text, reason = check(reply)
        message = entry["response"]["choices"][0]["message"] if entry["response"].get("choices") else {}
        log.write(group_id=group_id, step=step, model=model_name, attempt=attempt, seed=seed,
                  cache_key=entry["key"], reason=reason, seconds=entry.get("seconds"),
                  usage=entry["response"].get("usage"),
                  finish_reason=(entry["response"].get("choices") or [{}])[0].get("finish_reason"),
                  had_reasoning=bool(message.get("reasoning_content")))
        if reason is None:
            return {"raw": cleaned, "text": text, "attempt": attempt, "seed": seed, "cache_key": entry["key"]}
    return None


def check_description(post_text: str) -> Callable:
    def check(reply):
        cleaned = clean_output(reply)
        if cleaned is None:
            return None, None, "refusal_or_empty"
        text = normalize(cleaned)
        if not text:
            return cleaned, text, "empty"
        # No English word (by the level rule), so that the writer cannot reuse the human's
        # English words; names and acronyms (iPhone, 卡拉OK, NBA) may stay, as they do not count.
        if english_word_indices(tokenize(text)):
            return cleaned, text, "english_in_description"
        if "\n" in cleaned.strip() or len(text) > 100:
            return cleaned, text, "not_one_sentence"
        if text == post_text:
            return cleaned, text, "copy"
        if SequenceMatcher(None, text, DESCRIBE_INSTRUCTION).ratio() >= 0.6:  # it repeated the instruction
            return cleaned, text, "echo"
        return cleaned, text, None
    return check


DESCRIBE_INSTRUCTION = prompts.DESCRIBE["zh-en"].split("\n")[0]
LENGTH_WINDOW = (0.5, 1.6)   # an AI text must be within half and 1.6 times the human post's length
# Block B sentences are short (median 21 characters) and are never compared with the human
# sentence in the analysis (Q2 pairs an AI sentence with its own rewrite), so a wider window.
LENGTH_WINDOW_B = (0.4, 2.5)
MAX_EXTRA_ENGLISH = 3        # and have at most 3 English words more than the human post


def check_post(condition: str, human_text: str | None, target_chars: int | None, block: str,
               target_english: int | None = None) -> Callable:
    def check(reply):
        cleaned = clean_output(reply)
        if cleaned is None:
            return None, None, "refusal_or_empty"
        text = normalize(cleaned, lowercase=(block == "B"))
        reason = reject_reason(
            text, condition, human_text=human_text, raw=cleaned, target_chars=target_chars,
            length_window=LENGTH_WINDOW if block == "A" else LENGTH_WINDOW_B, block_a=(block == "A"),
        )
        if reason is None and target_english is not None and condition == "cs":
            if len(english_word_indices(tokenize(text))) > target_english + MAX_EXTRA_ENGLISH:
                reason = "too_much_english"
        if reason is None and block == "A" and not BLOCK_A_CHARS[0] <= len(text) <= BLOCK_A_CHARS[1]:
            reason = "length"
        return cleaned, text, reason
    return check


def describe(originals, client, config, log, workers=4) -> dict[str, dict | None]:
    """Pass 1: a description of every group's human post, by the fixed describer."""
    name = config["describer"]
    model = config["models"][name]

    def one(original):
        prompt = prompts.describe_prompt(original["pair"], original["text"])
        return original["id"], _attempts(
            client, name, model, lambda attempt: prompt, check_description(original["text"]),
            ("describe", prompts.DESCRIBE_VERSION, original["id"]), log, "describe", original["id"], 160,
        )

    with cf.ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(one, originals))


def n_english(original: dict) -> int:
    tokens = original.get("tokens") or tokenize(original["text"])
    return len(english_word_indices(tokens))


def write(originals, descriptions, assignment, model_name, client, config, log, step="write", workers=4):
    """Pass 2 (or 4): topic texts by one model, for the groups assigned to it."""
    model = config["models"][model_name]
    todo = [o for o in originals if assignment.get(o["id"]) == model_name and descriptions.get(o["id"])]

    def one(original):
        description = descriptions[original["id"]]["text"]
        target = len(original["text"])
        target_english = max(1, n_english(original)) if original["condition"] == "cs" else 0
        prompt = prompts.write_prompt(
            original["pair"], original["condition"], PLATFORM[original["source"]], description,
            n_chars=target, n_english=target_english,
        )
        return original["id"], _attempts(
            client, model_name, model, lambda attempt: prompt,
            check_post(original["condition"], original["text"], target, original["block"], target_english),
            (step, prompts.PROMPT_VERSION, model_name, original["id"]), log, step, original["id"], 512,
        )

    with cf.ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(one, todo))


def rewrite_mono(originals, topics, model_name, client, config, log, workers=4):
    """Pass 3 (Block B): the generator's Chinese-only rewrite of its own topic sentence."""
    model = config["models"][model_name]
    todo = [o for o in originals if topics.get(o["id"])]

    def one(original):
        topic = topics[original["id"]]
        prompt = prompts.mono_rewrite_prompt(original["pair"], topic["raw"])
        return original["id"], _attempts(
            client, model_name, model, lambda attempt: prompt,
            check_post("mono", None, len(topic["text"]), original["block"]),
            ("rewrite", prompts.PROMPT_VERSION, model_name, original["id"]), log, "rewrite", original["id"], 512,
        )

    with cf.ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(one, todo))


# --------------------------------------------------------------------------- records

def ai_record(original: dict, version: str, output: dict, model_name: str, config: dict,
              description: dict | None, step: str, date: str, describer: str | None = None) -> dict:
    """One AI record in the shared format (docs/data_format.md). ``describer`` names the
    model that wrote ``description`` when it is not the configured describer."""
    model = config["models"][model_name]
    text = normalize(output["raw"], lowercase=(original["block"] == "B"))  # the current normalize, as for human texts
    tokens = tokenize(text)
    server = config["api"] if model.get("api") else config["server"]  # an API model has no local server
    meta = {
        "prompt": prompts.PROMPT_VERSION,
        "step": step,
        "model": model_name,
        "model_file": model.get("file"),
        "quantization": model.get("quantization"),
        "family": model.get("family"),
        "server": server.get("name"),
        "server_version": server.get("version"),
        "server_args": model.get("server_args", []),
        "sampling": model.get("sampling", {}),
        "request_extras": model.get("extra_body", {}),
        "seed": output["seed"],
        "attempt": output["attempt"],
        "cache_key": output["cache_key"],
    }
    if description is not None:
        meta["topic"] = description["text"]
        meta["describer"] = describer or config["describer"]
        meta["describe_prompt"] = prompts.DESCRIBE_VERSION
    return {
        "id": f"{original['id']}.{version}.{model.get('short', model_name)}",
        "group_id": original["id"], "block": original["block"], "pair": original["pair"],
        "source": original["source"], "provenance": "ai",
        "condition": "mono" if version == "mono_rewrite" else original["condition"],
        "version": version, "date": date, "generator": f"{model['repo']}/{model['file']}",
        **({"split": original["split"]} if "split" in original else {}),
        "text": text, "text_raw": anonymize(output["raw"]),
        "tokens": tokens, "lang_tags": script_tags(tokens), "meta": meta,
    }


def summarize_log(path: Path) -> dict:
    """Per step and model: requests, accepted outputs and rejection reasons."""
    summary: dict = defaultdict(lambda: {"requests": 0, "reasons": defaultdict(int), "groups": set(),
                                         "accepted": set(), "first_try": set()})
    with open(path, encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            s = summary[(e["step"], e["model"])]
            s["requests"] += 1
            s["groups"].add(e["group_id"])
            if e["reason"] is None:
                s["accepted"].add(e["group_id"])
                if e["attempt"] == 1:
                    s["first_try"].add(e["group_id"])
            else:
                s["reasons"][e["reason"]] += 1
    out = {}
    for (step, model), s in sorted(summary.items()):
        n = len(s["groups"])
        out[f"{step}/{model}"] = {
            "groups": n, "requests": s["requests"], "accepted": len(s["accepted"]),
            "failed_groups": n - len(s["accepted"]),
            "first_try_accept_rate": round(len(s["first_try"]) / n, 4) if n else None,
            "rejections": dict(sorted(s["reasons"].items(), key=lambda kv: -kv[1])),
        }
    return out
