"""Build Block C, the Korean training pool and the Korean LM pool (docs/korean_plan.md, step 3).

    python scripts/ko_build.py           # needs results/korean/gate.json with "passed": true
    python scripts/ko_build.py --force   # build even though the gate failed (say so in the report)

Writes to data/processed/ko/ (git-ignored):

    block_c_dev.jsonl, block_c_test.jsonl   human Block C records; the test file is opened once, at the end
    train_pool.jsonl                        human groups outside Block C, for training our maxent detector
    lm_pool.jsonl                           every other usable comment, tokens only, for the trigram LM
    summary.json                            counts (committed copy: results/korean/data.json)

1. Every comment is normalized and checked (``csdetect.korean.rule.prepare_post``); exact
   duplicate texts are kept once.
2. Block C, as redesigned after the failed gate (docs/korean_plan.md, "Deviation, 1 December"),
   has three groups of human comments:
   * code-switched: every comment the screener verified at level 1 or 2
     (data/annotation/ko_verified_*.jsonl; ``cs_level`` is the screener's level);
   * Korean-only: for each of them, a comment of the same source and nearest length with no
     Latin letter (``meta.matched_to`` names its partner, and it takes the partner's split,
     so the two can be compared pair by pair);
   * Latin control (``condition`` "mono", ``meta.ko_group`` "latin_control"): the gate's
     comments the screener rated 0, i.e. a random sample of comments with Latin letters but no
     real English (acronyms, names, titles). They get no AI comment.
3. Code-switched comments are split 1/3 dev, 2/3 test by group within each source
   (``csdetect.evaluation.splits.assign_splits``); so is the control.
4. The training pool is drawn as before from rule level 1-2 comments (sources capped,
   length-matched Korean-only), leaving out every comment that was rated by hand. No split.
5. Everything else that is usable goes to the LM pool: it is never a Block C or training text.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from csdetect.data.blocks import cap_sources, length_matched_sample  # noqa: E402
from csdetect.evaluation.splits import assign_splits  # noqa: E402
from csdetect.io import read_jsonl, write_jsonl  # noqa: E402
from csdetect.korean import rule  # noqa: E402
from csdetect.korean.loaders import load_korean  # noqa: E402
from csdetect.schema import validate_records  # noqa: E402

CONFIG = json.loads((REPO_ROOT / "configs" / "korean.json").read_text(encoding="utf-8"))
RAW = REPO_ROOT / "data" / "raw"
OUT = REPO_ROOT / "data" / "processed" / "ko"
GATE = REPO_ROOT / "results" / "korean" / "gate.json"
ANNOTATION = REPO_ROOT / "data" / "annotation"
SUMMARY = REPO_ROOT / "results" / "korean" / "data.json"


def prepared_posts() -> list[dict]:
    seen, out = set(), []
    for post in load_korean(RAW, CONFIG["sources"]):
        p = rule.prepare_post(post)
        if p["reasons"] or p["text"] in seen:
            continue
        seen.add(p["text"])
        out.append(p)
    return out


def draw(cs_posts: list[dict], mono_posts: list[dict], n_cs: int, seed: int) -> tuple[list[dict], list[dict]]:
    """``n_cs`` code-switched human records (sources capped) and their length-matched Korean-only ones."""
    rng = random.Random(seed)
    cs_posts = sorted(cs_posts, key=lambda p: p["id"])
    rng.shuffle(cs_posts)
    cs_records = [rule.make_human_record(p, "cs", p["level"]) for p in cs_posts]
    cs_records = cap_sources(cs_records, CONFIG["block"]["max_source_share"], seed=seed)[:n_cs]
    mono_chosen = length_matched_sample(cs_records, mono_posts, seed=seed)
    mono_records = [rule.make_human_record(p, "mono", 0) for p in mono_chosen]
    return cs_records, mono_records


def verified_levels() -> dict[str, int]:
    """The screener's level for every verified code-switched comment (1 or 2)."""
    levels = {}
    for f in sorted(ANNOTATION.glob("ko_verified_*.jsonl")):
        for r in read_jsonl(f):
            levels[r["id"]] = int(r["level"])
    return levels


def rated_ids() -> set[str]:
    """Every comment rated by hand (gate and verification sheets): kept out of the training pool."""
    return {r["id"] for f in ANNOTATION.glob("ko_*key.jsonl") for r in read_jsonl(f)}


def gate_zero_ids() -> list[str]:
    """Gate comments the screener rated 0: Latin letters without real English."""
    from csdetect.io import find_table, read_table
    rows = read_table(find_table(ANNOTATION / "ko_gate.xlsx"))
    return sorted(r["id"] for r in rows if str(r["level"]).strip() == "0")


def matched_pairs(cs_records: list[dict], mono_posts: list[dict], seed: int) -> list[tuple[dict, dict]]:
    """Each code-switched record with an unused Korean-only post of the same source and
    nearest length (random order, so no record is favoured)."""
    rng = random.Random(seed)
    by_source: dict[str, list[dict]] = {}
    for p in sorted(mono_posts, key=lambda p: p["id"]):
        by_source.setdefault(p["source"], []).append(p)
    pools = {}
    for source, posts in by_source.items():
        rng.shuffle(posts)
        lengths: dict[int, list[dict]] = {}
        for p in posts:
            lengths.setdefault(p["n_chars"], []).append(p)
        pools[source] = lengths
    order = sorted(cs_records, key=lambda r: r["id"])
    rng.shuffle(order)
    pairs = []
    for r in order:
        lengths, target = pools[r["source"]], len(r["text"])
        best = min((n for n, b in lengths.items() if b), key=lambda n: (abs(n - target), n))
        pairs.append((r, lengths[best].pop()))
    return pairs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="build although the gate did not pass")
    args = parser.parse_args(argv)
    gate = json.loads(GATE.read_text(encoding="utf-8")) if GATE.exists() else None
    if not (gate and gate["passed"]) and not args.force:
        raise SystemExit("the Korean gate has not passed (scripts/ko_gate.py decide); use --force only "
                         "if the team decided to go ahead anyway, and report it")
    seed = CONFIG["seed"]
    posts = prepared_posts()
    cs = [p for p in posts if p["level"] >= 1]
    mono = [p for p in posts if p["level"] == 0 and not p["has_latin"]]
    print(f"{len(posts):,} usable comments: {len(cs):,} code-switched, {len(mono):,} Korean-only", flush=True)

    # Block C: verified code-switched comments, matched Korean-only partners, Latin control.
    by_id = {p["id"]: p for p in posts}
    verified = verified_levels()
    missing = sorted(i for i in verified if i not in by_id)
    if missing:
        raise SystemExit(f"{len(missing)} verified comments are not usable posts (first: {missing[:3]})")
    block_cs = []
    for i in sorted(verified):
        r = rule.make_human_record(by_id[i], "cs", verified[i])
        r["meta"] = {"ko_group": "verified_cs", "rule_level": by_id[i]["level"]}
        block_cs.append(r)
    splits = assign_splits(block_cs, seed=seed)
    block_mono = []
    for r, p in matched_pairs(block_cs, mono, seed):
        r["split"] = splits[r["id"]]
        m = rule.make_human_record(p, "mono", 0)
        m["split"] = r["split"]
        m["meta"] = {"ko_group": "matched_mono", "matched_to": r["id"]}
        block_mono.append(m)
    control = []
    for i in gate_zero_ids():
        if i in by_id:
            c = rule.make_human_record(by_id[i], "mono", 0)
            c["meta"] = {"ko_group": "latin_control", "rule_level": by_id[i]["level"]}
            control.append(c)
    control_splits = assign_splits(control, seed=seed + 7)
    for c in control:
        c["split"] = control_splits[c["id"]]
    block = block_cs + block_mono + control

    # Training pool, from what Block C did not take.
    used = {r["id"] for r in block} | rated_ids()
    pool_cs, pool_mono = [], []
    if CONFIG["train_pool"]["cs_groups"]:
        rest_cs = [p for p in cs if p["id"] not in used]
        rest_mono = [p for p in mono if p["id"] not in used]
        pool_cs, pool_mono = draw(rest_cs, rest_mono, CONFIG["train_pool"]["cs_groups"], seed + 1)
    train_pool = pool_cs + pool_mono
    for r in train_pool:
        r["meta"] = {"ko_role": "train_pool"}

    problems = validate_records(block + train_pool, check_groups=True)
    if problems:
        raise SystemExit("invalid records:\n" + "\n".join(problems[:20]))

    used |= {r["id"] for r in train_pool}
    texts = {r["text"] for r in block + train_pool}
    lm_pool = [{"id": p["id"], "source": p["source"], "tokens": p["tokens"]}
               for p in posts if p["id"] not in used and p["text"] not in texts]

    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("dev", "test"):
        write_jsonl([r for r in block if r["split"] == split], OUT / f"block_c_{split}.jsonl")
    write_jsonl(train_pool, OUT / "train_pool.jsonl")
    write_jsonl(lm_pool, OUT / "lm_pool.jsonl")

    def counts(records):
        return {f"{s}/{c}": n for (s, c), n in sorted(Counter((r.get("split", "pool"), r["condition"]) for r in records).items())}

    summary = {
        "rule_version": rule.RULE_VERSION, "seed": seed, "gate_passed": bool(gate and gate["passed"]),
        "usable": len(posts), "code_switched": len(cs), "korean_only": len(mono),
        "block_c": counts(block),
        "design": "exploratory after the failed gate: verified code-switched, matched Korean-only, Latin control",
        "block_c_groups": dict(Counter(f"{r.get('split')}/{r['meta']['ko_group']}" for r in block)),
        "block_c_by_source": dict(Counter(f"{r['source']}/{r['meta']['ko_group']}" for r in block)),
        "block_c_levels": dict(Counter(r["cs_level"] for r in block_cs)),
        "train_pool": counts(train_pool),
        "lm_pool_texts": len(lm_pool), "lm_pool_tokens": sum(len(r["tokens"]) for r in lm_pool),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
