"""The Korean gate (docs/korean_plan.md, step 1; research_plan.md, section 5.6).

    python scripts/ko_gate.py sample    # 300 random candidates -> data/annotation/ko_gate.xlsx
    python scripts/ko_gate.py decide    # read your levels back -> results/korean/gate.json

1. ``sample`` loads BEEP!, NSMC and KOTE, normalizes every comment, keeps the candidates
   (``csdetect.data.candidates.is_candidate``: at least 4 Hangul syllables and a Latin word
   of 3+ letters that is not all capitals) that pass the Block C filters, and draws 300 at
   random, a third from each source. The sheet shows only the id, the source and the
   normalized text: the rule's level is kept apart (data/annotation/ko_gate_key.jsonl), so
   it cannot sway the screener.
2. You fill in the ``level`` column by hand: 0 (no real code-switching: names, titles,
   lyrics, brands, acronyms, an English sentence quoted), 1 (single inserted English
   words), 2 (an English phrase, three or more English words, or an English word with a
   Korean ending), or "x" for a comment you cannot judge.
3. ``decide`` counts the comments you put at level 1 or 2. At least 100 of 300: Block C
   goes ahead. Fewer: Block C is dropped, and the count is the result we report. It also
   reports how well the Korean rule agrees with you (Cohen's kappa), since the rule picks
   Block C's comments.

Both numbers (300 and 100) were fixed in the plan before anyone looked at the data.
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

from csdetect.data.candidates import is_candidate  # noqa: E402
from csdetect.evaluation.agreement import cohen_kappa  # noqa: E402
from csdetect.io import find_table, read_jsonl, read_table, write_jsonl, write_xlsx  # noqa: E402
from csdetect.korean import rule  # noqa: E402
from csdetect.korean.loaders import load_korean  # noqa: E402

CONFIG = json.loads((REPO_ROOT / "configs" / "korean.json").read_text(encoding="utf-8"))
RAW = REPO_ROOT / "data" / "raw"
ANNOTATION = REPO_ROOT / "data" / "annotation"
SHEET = ANNOTATION / "ko_gate.xlsx"
KEY = ANNOTATION / "ko_gate_key.jsonl"
OUT = REPO_ROOT / "results" / "korean" / "gate.json"

NOTES = [
    "Korean gate: give every comment a level by hand. Do not look up what the rule said.",
    "0 = no real code-switching: names (people, groups, broadcasters), titles, song lyrics, brands, "
    "acronyms, a quoted English sentence, or English written in Hangul only.",
    "1 = single English words inserted into Korean (이 영화 진짜 boring 했음).",
    "2 = an English phrase of two or more words, three or more English words, or an English word "
    "with a Korean ending attached (deadline이라서).",
    "x = cannot judge (garbled, not Korean). Leave a short note if useful.",
    "Some BEEP! comments are offensive: they were collected for hate-speech research. Judge only the language.",
]


def candidates(seed: int) -> list[dict]:
    posts = load_korean(RAW, CONFIG["sources"])
    print(f"{len(posts):,} comments loaded", flush=True)
    out, seen = [], set()
    for post in posts:
        if not is_candidate(post["raw"], "ko-en"):
            continue
        p = rule.prepare_post(post)
        if p["reasons"] or p["text"] in seen:
            continue
        seen.add(p["text"])
        out.append(p)
    print("candidates passing the filters:", dict(Counter(p["source"] for p in out)), flush=True)
    return out


def files(rnd: int) -> tuple[Path, Path, Path]:
    """Round 1 is the original gate; a later round is a fresh sample with the same procedure and bar."""
    if rnd == 1:
        return SHEET, KEY, OUT
    return (ANNOTATION / f"ko_gate_{rnd}.xlsx", ANNOTATION / f"ko_gate_{rnd}_key.jsonl",
            OUT.parent / f"gate_{rnd}.json")


def rated_ids() -> set[str]:
    return {r["id"] for key in ANNOTATION.glob("ko_*key.jsonl") for r in read_jsonl(key)}


def sample(args) -> int:
    SHEET, KEY, _ = files(args.round)
    if SHEET.exists() and not args.force:
        raise SystemExit(f"{SHEET.relative_to(REPO_ROOT)} exists; pass --force to draw a new sample "
                         "(only before anyone has screened it)")
    seed = CONFIG["seed"] + (args.round - 1)
    pool = candidates(seed)
    if args.round > 1:
        used = rated_ids()
        pool = [p for p in pool if p["id"] not in used]
    rng = random.Random(seed)
    n = CONFIG["gate"]["sample_size"]
    sources = CONFIG["sources"]
    chosen = []
    for i, source in enumerate(sources):
        items = sorted((p for p in pool if p["source"] == source), key=lambda p: p["id"])
        want = n // len(sources) + (1 if i < n % len(sources) else 0)
        chosen += rng.sample(items, min(want, len(items)))
    rng.shuffle(chosen)
    ANNOTATION.mkdir(parents=True, exist_ok=True)
    rows = [{"n": i, "id": p["id"], "source": p["source"], "text": p["text"], "level": "", "note": ""}
            for i, p in enumerate(chosen, start=1)]
    write_xlsx(SHEET, ["n", "id", "source", "text", "level", "note"], rows,
               widths={"id": 18, "source": 8, "text": 80, "level": 8, "note": 30},
               wrap=("text", "note"), answers=("level", "note"), choices={"level": ["0", "1", "2", "x"]}, notes=NOTES)
    write_jsonl([{"id": p["id"], "rule_level": p["level"], "rule_version": rule.RULE_VERSION} for p in chosen], KEY)
    print(f"{len(rows)} comments -> {SHEET.relative_to(REPO_ROOT)} (the rule's levels are in "
          f"{KEY.relative_to(REPO_ROOT)}; do not open it before screening)")
    return 0


def decide(args) -> int:
    SHEET, KEY, OUT = files(args.round)
    rows = read_table(find_table(SHEET))
    key = {r["id"]: r["rule_level"] for r in read_jsonl(KEY)}
    levels = {r["id"]: r["level"].strip().lower() for r in rows}
    missing = [i for i, v in levels.items() if v not in ("0", "1", "2", "x")]
    if missing:
        raise SystemExit(f"{len(missing)} comments have no level yet (first: {missing[:3]})")
    judged = {i: int(v) for i, v in levels.items() if v != "x"}
    passing = sum(1 for v in judged.values() if v >= 1)
    gate = CONFIG["gate"]
    ids = sorted(judged)
    human_cs = [judged[i] >= 1 for i in ids]
    rule_cs = [key[i] >= 1 for i in ids]
    result = {
        "screened": len(levels), "cannot_judge": len(levels) - len(judged),
        "by_level": dict(sorted(Counter(levels.values()).items())),
        "level_1_or_2": passing, "min_passing": gate["min_passing"],
        "passed": passing >= gate["min_passing"],
        "by_source": {s: {"screened": sum(1 for r in rows if r["source"] == s),
                          "level_1_or_2": sum(1 for r in rows if r["source"] == s and judged.get(r["id"], 0) >= 1)}
                      for s in CONFIG["sources"]},
        "rule_version": rule.RULE_VERSION, "round": args.round,
        "rule_vs_screener": {
            "kappa_cs_or_not": round(cohen_kappa(rule_cs, human_cs), 4),
            "kappa_level": round(cohen_kappa([key[i] for i in ids], [judged[i] for i in ids]), 4),
            "rule_cs_screener_0": sum(1 for r, h in zip(rule_cs, human_cs) if r and not h),
            "rule_0_screener_cs": sum(1 for r, h in zip(rule_cs, human_cs) if h and not r),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print("GATE PASSED: build Block C (scripts/ko_build.py)" if result["passed"]
          else "GATE FAILED: Block C is dropped; report the counts above")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--force", action="store_true")
    s.add_argument("--round", type=int, default=1, help="1 = the original gate; 2+ = a fresh sample")
    d = sub.add_parser("decide")
    d.add_argument("--round", type=int, default=1)
    args = parser.parse_args(argv)
    return sample(args) if args.command == "sample" else decide(args)


if __name__ == "__main__":
    sys.exit(main())
