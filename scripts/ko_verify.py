"""Hand verification of the rule's code-switched Korean comments (after the failed gate).

    python scripts/ko_verify.py sample --batch 1 --n 400   # -> data/annotation/ko_verify_1.xlsx
    python scripts/ko_verify.py tally --batch 1            # -> results/korean/verify_1.json
    python scripts/ko_verify.py tally --batch 2 --upto 200 # a batch cut short: rows 1-200 only

The gate (ko_gate.py) failed: 85 of 300 random candidates were real code-switching
(results/korean/gate.json). That result stands and is reported. This script does something
else: it does not ask how common code-switching is, but checks, comment by comment, which of
the comments the rule calls code-switched really are, so that only verified comments can
enter an exploratory Block C (a deviation from research_plan.md, section 5.6, to be agreed
with the team and written down in docs/korean_plan.md).

1. ``sample`` draws N comments at random from those the Korean rule (ko1) puts at level 1 or
   2 and that pass the Block C filters, a third from each source as far as each has them,
   never one already in the gate sheet. The batch size is written to
   results/korean/verify_<batch>_plan.json **before** any rating, so that the number is
   fixed in advance (no rating until a result looks good, then stopping).
2. You fill in ``level`` with the gate's definitions (acronyms, names and titles are 0).
3. ``tally`` counts the comments you put at 1 or 2 (the verified ones) and the rule's
   precision, overall and per source. Only verified comments may be used as human
   code-switched comments later.
"""

from __future__ import annotations

import argparse
import datetime
import json
import random
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from csdetect.io import find_table, read_jsonl, read_table, write_jsonl, write_xlsx  # noqa: E402
from csdetect.korean import rule  # noqa: E402

import ko_gate  # noqa: E402

CONFIG = ko_gate.CONFIG
ANNOTATION = ko_gate.ANNOTATION
OUT = REPO_ROOT / "results" / "korean"

NOTES = [
    "Korean verification: give every comment a level by hand, with the same definitions as the gate.",
] + ko_gate.NOTES[1:]


def paths(batch: int) -> tuple[Path, Path, Path, Path]:
    return (ANNOTATION / f"ko_verify_{batch}.xlsx", ANNOTATION / f"ko_verify_{batch}_key.jsonl",
            OUT / f"verify_{batch}_plan.json", OUT / f"verify_{batch}.json")


def used_ids() -> set[str]:
    """Ids already rated: the gate sheet and every earlier verification batch."""
    ids = {r["id"] for r in read_jsonl(ko_gate.KEY)} if ko_gate.KEY.exists() else set()
    for key in ANNOTATION.glob("ko_verify_*_key.jsonl"):
        ids |= {r["id"] for r in read_jsonl(key)}
    return ids


def sample(args) -> int:
    sheet, key, plan, _ = paths(args.batch)
    if sheet.exists() and not args.force:
        raise SystemExit(f"{sheet.relative_to(REPO_ROOT)} exists; pass --force only before anyone has rated it")
    used = used_ids()
    pool = [p for p in ko_gate.candidates(CONFIG["seed"]) if p["level"] >= 1 and p["id"] not in used]
    print("rule code-switched candidates not yet rated:", dict(Counter(p["source"] for p in pool)), flush=True)
    rng = random.Random(CONFIG["seed"] + 1000 + args.batch)
    sources = CONFIG["sources"]
    by_source = {s: sorted((p for p in pool if p["source"] == s), key=lambda p: p["id"]) for s in sources}
    # a third from each source; a source that runs short gives its share to the others
    want = {s: 0 for s in sources}
    left = args.n
    while left > 0:
        open_ = [s for s in sources if want[s] < len(by_source[s])]
        if not open_:
            break
        for s in open_:
            if left == 0:
                break
            want[s] += 1
            left -= 1
    chosen = [p for s in sources for p in rng.sample(by_source[s], want[s])]
    rng.shuffle(chosen)
    ANNOTATION.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    plan.write_text(json.dumps({
        "batch": args.batch, "n": len(chosen), "requested": args.n, "by_source": want,
        "drawn_from": "rule level 1-2, Block C filters, not in the gate or an earlier batch",
        "rule_version": rule.RULE_VERSION, "seed": CONFIG["seed"] + 1000 + args.batch,
        "written": datetime.date.today().isoformat(),
    }, indent=2), encoding="utf-8")
    rows = [{"n": i, "id": p["id"], "source": p["source"], "text": p["text"], "level": "", "note": ""}
            for i, p in enumerate(chosen, start=1)]
    write_xlsx(sheet, ["n", "id", "source", "text", "level", "note"], rows,
               widths={"id": 18, "source": 8, "text": 80, "level": 8, "note": 30},
               wrap=("text", "note"), answers=("level", "note"), choices={"level": ["0", "1", "2", "x"]}, notes=NOTES)
    write_jsonl([{"id": p["id"], "rule_level": p["level"], "rule_version": rule.RULE_VERSION} for p in chosen], key)
    print(f"{len(rows)} comments ({want}) -> {sheet.relative_to(REPO_ROOT)}; "
          f"plan -> {plan.relative_to(REPO_ROOT)}")
    return 0


def tally(args) -> int:
    sheet, key_path, plan, out = paths(args.batch)
    rows = read_table(find_table(sheet))
    if args.upto:
        # The batch was cut short (time, not results): the sheet's order is random, so the
        # first N rows are a random subsample. The cut is recorded in the batch plan.
        rows = [r for r in rows if int(r["n"]) <= args.upto]
        p = json.loads(plan.read_text(encoding="utf-8"))
        if p.get("rated_upto") != args.upto:
            p.update({"rated_upto": args.upto, "cut_short": datetime.date.today().isoformat(),
                      "cut_reason": "annotator time; rows are in random order, so rows 1-N are a random subsample; "
                                    "decided before any detector was run"})
            plan.write_text(json.dumps(p, indent=2), encoding="utf-8")
    key = {r["id"]: r["rule_level"] for r in read_jsonl(key_path)}
    levels = {r["id"]: str(r["level"]).strip().lower() for r in rows}
    missing = [i for i, v in levels.items() if v not in ("0", "1", "2", "x")]
    if missing:
        raise SystemExit(f"{len(missing)} comments have no level yet (first: {missing[:3]})")
    judged = {i: int(v) for i, v in levels.items() if v != "x"}
    verified = sorted(i for i, v in judged.items() if v >= 1)

    def share(ids):
        ids = [i for i in ids if i in judged]
        return round(sum(judged[i] >= 1 for i in ids) / len(ids), 4) if ids else None

    result = {
        "batch": args.batch, "rated": len(levels), "cannot_judge": len(levels) - len(judged),
        "by_level": dict(sorted(Counter(levels.values()).items())),
        "verified_cs": len(verified),
        "rule_precision": share(list(levels)),
        "by_source": {s: {"rated": sum(1 for r in rows if r["source"] == s),
                          "verified_cs": sum(1 for r in rows if r["source"] == s and judged.get(r["id"], 0) >= 1),
                          "rule_precision": share([r["id"] for r in rows if r["source"] == s])}
                      for s in CONFIG["sources"]},
        "by_rule_level": {str(lv): {"rated": sum(1 for i in judged if key[i] == lv),
                                    "rule_precision": share([i for i in judged if key[i] == lv])} for lv in (1, 2)},
    }
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_jsonl([{"id": i, "level": judged[i]} for i in verified], ANNOTATION / f"ko_verified_{args.batch}.jsonl")
    print(json.dumps(result, indent=2))
    print(f"{len(verified)} verified code-switched comments -> data/annotation/ko_verified_{args.batch}.jsonl")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--batch", type=int, required=True)
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--force", action="store_true")
    t = sub.add_parser("tally")
    t.add_argument("--batch", type=int, required=True)
    t.add_argument("--upto", type=int, help="use only rows 1..N (a batch cut short; recorded in the plan)")
    args = parser.parse_args(argv)
    return sample(args) if args.command == "sample" else tally(args)


if __name__ == "__main__":
    sys.exit(main())
