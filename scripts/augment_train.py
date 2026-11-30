"""Augmentation for the detector lab (run 2): every AI training post of Block A, with two or
three words switched into English by the same generator (Q4's `swap` edit), as extra AI
training examples. Training split only: nothing from dev or test is edited or read.

    python scripts/augment_train.py        # -> data/processed/extra/ai_train_swap.jsonl

The edits use Q4's frozen prompt (csdetect/generation/attack_prompts.py, EDIT_SWAP) and its
checks (scripts/attack.py, check_edit): at least one English word by the level rule, about
as many tokens as the original, and not unchanged. Outputs are never edited.
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from attack import check_edit  # noqa: E402
from csdetect.codeswitch import script_tags  # noqa: E402
from csdetect.data.normalize import anonymize, normalize  # noqa: E402
from csdetect.data.tokenizer import tokenize  # noqa: E402
from csdetect.generation import attack_prompts as ap  # noqa: E402
from csdetect.generation import generate as gen  # noqa: E402
from csdetect.io import read_jsonl, write_jsonl  # noqa: E402

OUT = REPO_ROOT / "data" / "processed" / "extra" / "ai_train_swap.jsonl"


def main() -> int:
    config = gen.load_config()
    name = config["generators"][0]
    model = config["models"][name]
    train = [r for r in read_jsonl(REPO_ROOT / "data" / "processed" / "ai_block_a_train.jsonl")
             if r["version"] == "topic" and r["meta"]["model"] == name]
    os.environ.pop("CSDETECT_LLAMA_KEY", None)
    client = gen.LocalClient(config["api"])
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    log = gen.Log(gen.GENERATION_DIR / "logs" / f"{stamp}_augment_swap_{name}.jsonl")

    def one(r):
        prompt = ap.edit_prompt("swap", r["text"])
        return r, gen._attempts(client, name, model, lambda attempt: prompt, check_edit("swap", r["text"]),
                                ("augment_swap", ap.ATTACK_PROMPT_VERSION, name, r["id"]), log, "augment_swap",
                                r["id"], 512)

    records = []
    with cf.ThreadPoolExecutor(config["api"].get("workers", 8)) as ex:
        for r, out in ex.map(one, train):
            if not out:
                continue
            text = normalize(out["raw"])
            tokens = tokenize(text)
            records.append({**{k: r[k] for k in ("group_id", "block", "pair", "source", "provenance", "split", "date",
                                                 "generator")},
                            "id": f"{r['id']}.swap", "condition": "cs", "version": "topic", "text": text,
                            "text_raw": anonymize(out["raw"]), "tokens": tokens, "lang_tags": script_tags(tokens),
                            "meta": {**r["meta"], "step": "augment_swap", "edit_prompt": ap.ATTACK_PROMPT_VERSION,
                                     "edited_from": r["id"], "seed": out["seed"], "attempt": out["attempt"],
                                     "cache_key": out["cache_key"]}})
    write_jsonl(records, OUT)
    print(json.dumps(gen.summarize_log(log.path), indent=2, ensure_ascii=False))
    print(f"{len(records)} edited posts from {len(train)} AI training posts -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
