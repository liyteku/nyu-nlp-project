"""Apply the current ``normalize`` to the frozen Block A and B records and rebuild the LM pool.

    python scripts/renormalize.py

The groups of Blocks A and B were chosen once (scripts/build_data.py) and the AI texts
were generated for them, so a later change to ``normalize`` must not re-select posts.
This script keeps every record and its split, and recomputes only ``text``,
``text_raw``, ``tokens`` and ``lang_tags`` from the raw text of the source files. It then
rebuilds the LM pool from all other posts, normalized the same way. AI records are
re-normalized from the cleaned model outputs by ``scripts/generate_local.py assemble``.

Used once, on 26 November 2026, after the first shortcut probe (typography step in
csdetect/data/normalize.py). Counts go to data/processed/renormalize_summary.json.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from csdetect.codeswitch import script_tags  # noqa: E402
from csdetect.data.blocks import MAX_CHARS, MIN_CHARS, lm_pool  # noqa: E402
from csdetect.data.loaders import load_calvillo2020  # noqa: E402
from csdetect.data.normalize import anonymize, normalize  # noqa: E402
from csdetect.data.prepared import RAW_DIR, load_posts, load_prepared  # noqa: E402
from csdetect.data.tokenizer import tokenize  # noqa: E402
from csdetect.io import read_jsonl, write_jsonl  # noqa: E402

PROCESSED = REPO_ROOT / "data" / "processed"


def main() -> int:
    raw = {p["id"]: p["raw"] for p in load_posts(RAW_DIR)}
    for post in load_calvillo2020(RAW_DIR):
        raw[post["id"]] = post["raw"]
        raw[post["id"] + ".translation"] = post["translation"]
        raw[post["id"] + ".control"] = post["control"]
    summary = Counter()
    block_a_texts = set()
    for block in ("a", "b"):
        for split in ("train", "dev", "test"):
            path = PROCESSED / f"block_{block}_{split}.jsonl"
            if not path.exists():
                continue
            records = read_jsonl(path)
            for r in records:
                source_text = raw[r["id"]]
                text = normalize(source_text, lowercase=(block == "b"))
                summary[f"block_{block}/changed"] += text != r["text"]
                summary[f"block_{block}/records"] += 1
                if block == "a" and not MIN_CHARS <= len(text) <= MAX_CHARS:
                    summary["block_a/outside_length_limits_now"] += 1
                r["text"], r["text_raw"] = text, anonymize(source_text)
                r["tokens"] = tokenize(text)
                r["lang_tags"] = script_tags(r["tokens"])
                if block == "a":
                    block_a_texts.add(text)
            write_jsonl(records, path)
    pool = lm_pool(load_prepared(), block_a_texts)
    write_jsonl(pool, PROCESSED / "lm_pool.jsonl")
    summary["lm_pool/texts"] = len(pool)
    summary["lm_pool/tokens"] = sum(len(p["tokens"]) for p in pool)
    out = dict(sorted(summary.items()))
    (PROCESSED / "renormalize_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
