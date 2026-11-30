"""C-ReD (Qing et al., ACL Findings 2026; github.com/HeraldofLight/C-ReD) as v2's external test set:
a fixed sample of every domain (news, Q&A, film reviews, academic writing, compositions) and every
generator (9 LLMs, among them Claude 3.5 Haiku and Doubao 1.5 Pro, families v2 never trains on),
normalized like our own texts. Test only; the repository has no license file, so the data stay in
data/ and are never redistributed.

    python scripts/v2_cred.py        # data/raw/c-red/... -> data/processed/v2/cred.jsonl
"""

from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from csdetect.data.candidates import cs_level  # noqa: E402
from csdetect.data.normalize import normalize  # noqa: E402
from csdetect.data.tokenizer import tokenize  # noqa: E402
from csdetect.io import write_jsonl  # noqa: E402

CONFIG = json.loads((REPO_ROOT / "configs" / "v2.json").read_text(encoding="utf-8"))["cred"]
ROOT = REPO_ROOT / "data" / "raw" / "c-red" / "C-ReD-main" / "benchmark data"
OUT = REPO_ROOT / "data" / "processed" / "v2" / "cred.jsonl"


def main() -> int:
    csv.field_size_limit(10 ** 8)
    rng = random.Random(CONFIG["seed"])
    records = []
    for path in sorted(ROOT.glob("*/*.csv")):
        domain = path.parent.name
        generator = path.stem.split("_")[-1]
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if (r.get("text") or "").strip()]
        n = CONFIG["human_per_domain"] if generator == "human" else CONFIG["per_domain_generator"]
        for r in rng.sample(rows, min(n, len(rows))):
            text = normalize(r["text"])
            if not text:
                continue
            tokens = tokenize(text)
            human = generator == "human"
            records.append({
                "id": f"cred-{domain.replace(' ', '_')}-{generator}-{r['id']}", "group_id": f"cred-{domain}-{r['id']}",
                "source": "c-red", "pair": "zh-en", "provenance": "human" if human else "ai",
                "condition": "cs" if cs_level(tokens) >= 1 else "mono", "version": "original" if human else "cred",
                "split": "test", "text": text, "tokens": tokens,
                "meta": {"domain": domain, "generator": generator, "label": r.get("label"),
                         "v2_platform": "cred", "v2_pool": "cred", "v1_evaluated": False},
            })
    write_jsonl(records, OUT)
    print(len(records), "records;", dict(Counter((r["meta"]["domain"], r["provenance"]) for r in records)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
