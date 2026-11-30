"""Which English words people and each generator mix into Chinese posts, and how well the AI texts match.

    python scripts/english_usage.py

For the code-switched human originals and the AI topic texts of each main generator in the
Block A train and dev splits (the test split is not read):

* English words per post, counted by the level rule (csdetect.data.candidates), distinct
  words, the share of all English words that the 20 most frequent cover, the overlap of the
  50 most frequent with the human ones (Jaccard), and the 20 most frequent words themselves
  (single words only, no post text);
* for the AI texts, against the human post of the same group (the prompt gave its length
  and its number of English words): the mean ratio of lengths, the mean difference in
  English words, and the share of texts with exactly the human post's number.

Chinese-only posts are summarized by length only. Results go to results/tables/english_usage.json.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from csdetect.data.candidates import english_word_indices  # noqa: E402
from csdetect.io import read_jsonl  # noqa: E402

PROCESSED = REPO_ROOT / "data" / "processed"
TABLES = REPO_ROOT / "results" / "tables"


def english_words(record: dict) -> list[str]:
    tokens = record["tokens"]
    return [tokens[i].lower() for i in english_word_indices(tokens)]


def summary(records: list[dict], human_top: set[str] | None) -> dict:
    words = Counter()
    per_post = []
    for r in records:
        w = english_words(r)
        words.update(w)
        per_post.append(len(w))
    total = sum(words.values())
    top50 = {w for w, _ in words.most_common(50)}
    out = {
        "posts": len(records),
        "english_words_per_post": round(total / len(records), 3) if records else None,
        "distinct_words": len(words),
        "top20_share": round(sum(c for _, c in words.most_common(20)) / total, 4) if total else None,
        "top20": [[w, c] for w, c in words.most_common(20)],
    }
    if human_top is not None:
        out["top50_jaccard_with_human"] = round(len(top50 & human_top) / len(top50 | human_top), 4)
    return out, top50


def main() -> int:
    human, ai = [], []
    for split in ("train", "dev"):
        human += read_jsonl(PROCESSED / f"block_a_{split}.jsonl")
        path = PROCESSED / f"ai_block_a_{split}.jsonl"
        if path.exists():
            ai += [r for r in read_jsonl(path) if r["version"] == "topic"]
    originals = {r["id"]: r for r in human}
    config = json.loads((REPO_ROOT / "configs" / "generation.json").read_text(encoding="utf-8"))
    out = {}
    human_cs = [r for r in human if r["condition"] == "cs"]
    out["human"], human_top = summary(human_cs, None)
    for generator in config["generators"]:
        texts = [r for r in ai if r["meta"]["model"] == generator]
        if not texts:
            continue
        cs = [r for r in texts if r["condition"] == "cs"]
        entry, _ = summary(cs, human_top)
        diffs = [len(english_words(r)) - len(english_words(originals[r["group_id"]])) for r in cs]
        ratios = {cond: [len(r["text"]) / len(originals[r["group_id"]]["text"]) for r in texts if r["condition"] == cond]
                  for cond in ("cs", "mono")}
        entry["english_minus_human"] = round(sum(diffs) / len(diffs), 3) if diffs else None
        entry["english_equal_to_human"] = round(sum(d == 0 for d in diffs) / len(diffs), 4) if diffs else None
        entry["length_ratio"] = {cond: round(sum(v) / len(v), 3) for cond, v in ratios.items() if v}
        out[generator] = entry
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "english_usage.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for side, entry in out.items():
        print(side, {k: v for k, v in entry.items() if k != "top20"})
        print("   ", " ".join(f"{w}({c})" for w, c in entry["top20"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
