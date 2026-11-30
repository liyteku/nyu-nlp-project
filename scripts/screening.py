"""The screening loop: the code-switching level rule against independent judges.

HANDOVER.md, step 3. Each round

1. ``sample`` draws posts that could enter Block A and contain Latin
   letters, stratified by source and rule level, never reusing a post from
   an earlier round, and writes them in batches for the judges (id and
   normalized text only; the rule's level stays in a separate key file);
2. the judges label each post with Task 1 of docs/annotation_guidelines.md
   and write ``judge<k>.jsonl`` files of {"id", "cs_level", "drop", "note"};
3. ``compare`` prints the confusion matrix, Cohen's kappa for the three
   levels and for yes/no (level 0 against 1-2), the drop agreement, and
   writes every disagreement to ``disagreements.tsv`` for fixing the rule.

Files go to data/annotation/screening/round<N>/ (outside git: they hold
post text).

    python scripts/screening.py sample --round 1 --per-cell 50 --seed 1
    python scripts/screening.py compare --round 1

The final check (round 4) can also be labeled by a person, as a human anchor:

    python scripts/screening.py hand-sample --annotator lewis      # 100 posts -> round4/hand_lewis.xlsx
    python scripts/screening.py hand-compare --annotator lewis     # -> round4/agreement_hand_lewis.json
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

from csdetect.data.prepared import load_prepared  # noqa: E402
from csdetect.evaluation.agreement import cohen_kappa  # noqa: E402
from csdetect.io import find_table, read_jsonl, read_table, write_jsonl, write_xlsx  # noqa: E402

OUT = REPO_ROOT / "data" / "annotation" / "screening"
SOURCES = ("weibo_senti_100k", "reddit_china_irl")


def round_dir(n: int) -> Path:
    return OUT / f"round{n}"


def used_ids(before_round: int) -> set[str]:
    ids = set()
    for path in OUT.glob("round*/key.jsonl"):
        if int(path.parent.name[5:]) != before_round:
            ids.update(r["id"] for r in read_jsonl(path))
    return ids


def screenable(post: dict) -> bool:
    """Could enter Block A as code-switched, apart from the level and the
    mostly-English test (which the judges check), and has Latin letters."""
    return post["has_latin"] and not (set(post["reasons"]) - {"mostly_english"})


def cmd_sample(args) -> None:
    posts = [p for p in load_prepared() if p["source"] in SOURCES and screenable(p)]
    seen_texts, unique = set(), []
    for post in posts:
        if post["text"] not in seen_texts:
            seen_texts.add(post["text"])
            unique.append(post)
    exclude = used_ids(args.round)
    rng = random.Random(args.seed)
    picked = []
    for source in SOURCES:
        for level in (0, 1, 2):
            cell = [p for p in unique if p["source"] == source and p["level"] == level and p["id"] not in exclude]
            n = min(args.per_cell, len(cell))
            picked.extend(rng.sample(cell, n))
            print(f"{source:<18} level {level}: {len(cell):>6} posts, sampled {n}")
    rng.shuffle(picked)
    out = round_dir(args.round)
    out.mkdir(parents=True, exist_ok=True)
    k = args.judges
    for j in range(k):
        write_jsonl([{"id": p["id"], "text": p["text"]} for p in picked[j::k]], out / f"batch{j + 1}.jsonl")
    write_jsonl(
        [{"id": p["id"], "source": p["source"], "rule_level": p["level"], "mostly_english": p["mostly_english"],
          "text": p["text"]} for p in picked],
        out / "key.jsonl",
    )
    print(f"wrote {len(picked)} posts in {k} batches to {out}")


def cmd_sample_final(args) -> None:
    """The final check of the frozen rule: code-switched posts drawn from the
    Block A human posts of the train and dev splits (never the test split),
    and rule-level-0 posts with Latin letters, none used in a tuning round."""
    exclude = used_ids(args.round)
    block_a = []
    for split in ("train", "dev"):
        block_a += [r for r in read_jsonl(REPO_ROOT / "data" / "processed" / f"block_a_{split}.jsonl")
                    if r["condition"] == "cs" and r["provenance"] == "human"]
    block_a_ids = {r["id"] for r in block_a}
    posts = {p["id"]: p for p in load_prepared() if p["source"] in SOURCES}
    rng = random.Random(args.seed)
    picked = []
    for source in SOURCES:
        cs = [posts[r["id"]] for r in block_a if r["source"] == source and r["id"] not in exclude]
        zero = [p for p in posts.values() if p["source"] == source and screenable(p) and p["level"] == 0
                and not p["mostly_english"] and p["id"] not in exclude and p["id"] not in block_a_ids]
        picked += rng.sample(cs, args.per_cell) + rng.sample(zero, args.per_cell)
        print(f"{source}: {len(cs)} Block A code-switched posts, {len(zero)} level-0 posts; {args.per_cell} of each")
    rng.shuffle(picked)
    out = round_dir(args.round)
    out.mkdir(parents=True, exist_ok=True)
    for j in range(args.judges):
        write_jsonl([{"id": p["id"], "text": p["text"]} for p in picked[j::args.judges]], out / f"batch{j + 1}.jsonl")
    write_jsonl(
        [{"id": p["id"], "source": p["source"], "rule_level": p["level"], "mostly_english": p["mostly_english"],
          "in_block_a": p["id"] in block_a_ids, "text": p["text"]} for p in picked],
        out / "key.jsonl",
    )
    print(f"wrote {len(picked)} posts in {args.judges} batches to {out}")


def cmd_compare(args) -> None:
    out = round_dir(args.round)
    key = {r["id"]: r for r in read_jsonl(out / "key.jsonl")}
    judged = {}
    for path in sorted(out.glob("judge*.jsonl")):
        for r in read_jsonl(path):
            judged[r["id"]] = r
    missing = set(key) - set(judged)
    print(f"round {args.round}: {len(key)} posts, {len(judged)} judged, {len(missing)} missing")

    drop_rule = {i for i, r in key.items() if r["mostly_english"]}
    drop_judge = {i for i, r in judged.items() if r.get("drop")}
    print(f"drops: rule (mostly English) {len(drop_rule)}, judges {len(drop_judge)}, both {len(drop_rule & drop_judge)}")
    print("  judge drop reasons:", Counter(str(judged[i]["drop"]) for i in drop_judge).most_common())

    both_keep = [i for i in key if i in judged and i not in drop_rule and i not in drop_judge]
    rule = [key[i]["rule_level"] for i in both_keep]
    judge = [int(judged[i]["cs_level"]) for i in both_keep]
    report = {"round": args.round, "n": len(both_keep)}
    print(f"\nlevel agreement on {len(both_keep)} posts both keep (rows: rule, columns: judge)")
    print("        judge0 judge1 judge2")
    for a in (0, 1, 2):
        print(f"rule{a}  " + " ".join(f"{sum(1 for x, y in zip(rule, judge) if x == a and y == b):>6}" for b in (0, 1, 2)))
    report["kappa_levels"] = cohen_kappa(rule, judge)
    report["kappa_yes_no"] = cohen_kappa([x > 0 for x in rule], [y > 0 for y in judge])
    report["agree_levels"] = sum(x == y for x, y in zip(rule, judge)) / len(rule)
    report["agree_yes_no"] = sum((x > 0) == (y > 0) for x, y in zip(rule, judge)) / len(rule)
    for source in SOURCES:
        ids = [i for i in both_keep if key[i]["source"] == source]
        r = [key[i]["rule_level"] > 0 for i in ids]
        j = [int(judged[i]["cs_level"]) > 0 for i in ids]
        report[f"kappa_yes_no_{source}"] = cohen_kappa(r, j) if ids else None
    block_a = [i for i in both_keep if key[i].get("in_block_a")]
    if block_a:  # the final check: how many Block A code-switched posts the judges call code-switched
        report["block_a_precision"] = sum(int(judged[i]["cs_level"]) > 0 for i in block_a) / len(block_a)
        report["block_a_n"] = len(block_a)
        report["block_a_dropped_by_judges"] = sum(1 for i in key if key[i].get("in_block_a") and i in drop_judge)
    print(json.dumps(report, indent=2))
    (out / "agreement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = ["id\tsource\trule_level\tjudge_level\trule_drop\tjudge_drop\tnote\ttext"]
    for i, r in key.items():
        j = judged.get(i)
        if j is None:
            continue
        rule_drop = r["mostly_english"]
        judge_drop = j.get("drop") or ""
        if (r["rule_level"] != int(j["cs_level"])) or (bool(rule_drop) != bool(judge_drop)):
            lines.append("\t".join(str(x).replace("\t", " ") for x in (
                i, r["source"], r["rule_level"], j["cs_level"], rule_drop, judge_drop, j.get("note", ""), r["text"])))
    (out / "disagreements.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines) - 1} disagreements written to {out / 'disagreements.tsv'}")


def cmd_hand_sample(args) -> None:
    """A human anchor for the final check (HANDOVER.md, step 3): ``n`` of its posts, half of
    them code-switched by the rule, for one person to label with Task 1 of the guidelines.
    The file shows the text the judges saw, without the rule's or the judges' answers."""
    from annotation_files import SHEETS  # the Excel layout of the annotation tables (scripts/ is on the path)

    out = round_dir(args.round)
    path = out / f"hand_{args.annotator}.xlsx"
    existing = [p.name for p in (path, path.with_suffix(".tsv")) if p.exists()]
    if existing:
        raise SystemExit(f"{existing} exists; not overwriting")
    key = read_jsonl(out / "key.jsonl")
    rng = random.Random(args.seed)
    yes = [r for r in key if r["rule_level"] > 0]
    no = [r for r in key if r["rule_level"] == 0]
    picked = rng.sample(yes, args.n // 2) + rng.sample(no, args.n - args.n // 2)
    rng.shuffle(picked)
    rows = [{"id": r["id"], "text": r["text"], "cs_level": "", "drop": "", "note": ""} for r in picked]
    write_xlsx(path, rows=rows, **SHEETS["hand"])
    print(f"wrote {len(picked)} posts to {path}")


def cmd_hand_compare(args) -> None:
    """The person's levels against the rule and against the judges, and the Block A precision."""
    out = round_dir(args.round)
    key = {r["id"]: r for r in read_jsonl(out / "key.jsonl")}
    judged = {r["id"]: r for p in sorted(out.glob("judge*.jsonl")) for r in read_jsonl(p)}
    # However Excel, WPS or an editor saved the file (csdetect.io.read_table).
    rows = [r for r in read_table(find_table(out / f"hand_{args.annotator}.tsv"))
            if r.get("cs_level") in ("0", "1", "2")]
    hand = {r["id"]: (int(r["cs_level"]), bool(r.get("drop"))) for r in rows}
    kept = [i for i in hand if not hand[i][1] and not key[i]["mostly_english"]]
    report = {"round": args.round, "annotator": args.annotator, "labeled": len(hand), "kept": len(kept)}
    others = {
        "rule": lambda i: key[i]["rule_level"],
        "judges": lambda i: int(judged[i]["cs_level"]) if i in judged and not judged[i].get("drop") else None,
    }
    for name, other in others.items():
        ids = [i for i in kept if other(i) is not None]
        if not ids:
            continue
        a, b = [hand[i][0] for i in ids], [other(i) for i in ids]
        report[f"vs_{name}"] = {
            "n": len(ids),
            "kappa_levels": round(cohen_kappa(a, b), 4),
            "kappa_yes_no": round(cohen_kappa([x > 0 for x in a], [y > 0 for y in b]), 4),
            "agree_yes_no": round(sum((x > 0) == (y > 0) for x, y in zip(a, b)) / len(ids), 4),
        }
    block_a = [i for i in kept if key[i].get("in_block_a")]
    if block_a:
        report["block_a_precision"] = round(sum(hand[i][0] > 0 for i in block_a) / len(block_a), 4)
        report["block_a_n"] = len(block_a)
    print(json.dumps(report, indent=2))
    (out / f"agreement_hand_{args.annotator}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hand-sample")
    h.add_argument("--round", type=int, default=4)
    h.add_argument("--annotator", required=True)
    h.add_argument("--n", type=int, default=100)
    h.add_argument("--seed", type=int, default=0)
    hc = sub.add_parser("hand-compare")
    hc.add_argument("--round", type=int, default=4)
    hc.add_argument("--annotator", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--round", type=int, required=True)
    s.add_argument("--per-cell", type=int, default=50)
    s.add_argument("--judges", type=int, default=3)
    s.add_argument("--seed", type=int, default=0)
    f = sub.add_parser("sample-final")
    f.add_argument("--round", type=int, required=True)
    f.add_argument("--per-cell", type=int, default=50)
    f.add_argument("--judges", type=int, default=2)
    f.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("compare")
    c.add_argument("--round", type=int, required=True)
    args = parser.parse_args(argv)
    {"sample": cmd_sample, "sample-final": cmd_sample_final, "compare": cmd_compare,
     "hand-sample": cmd_hand_sample, "hand-compare": cmd_hand_compare}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
