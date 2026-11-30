"""Files for annotation tasks 2 and 3, and their scores (docs/annotation_guidelines.md).

    python scripts/annotation_files.py make --annotators lewis levi
    python scripts/annotation_files.py score --annotators lewis levi
    python scripts/annotation_files.py to-xlsx --annotators lewis      # old text tables -> Excel

Task 2, blind test: 100 human and 100 AI code-switched posts from the Block A dev split,
from 200 different groups, with the AI posts split evenly between the main generators.
Every annotator gets the same shuffled items in data/annotation/blind_<annotator>.xlsx,
with the columns item, text, guess, natural, seen.

Task 3, language tags: 100 more code-switched posts from the Block A dev split, half
human and half AI, none of them in task 2 and from other groups where there are enough.
One row per token that the script rule tags ``en`` or ``mixed``, in
data/annotation/tags_<annotator>.xlsx, with the columns item, token_index, token, context,
choice, note; ``context`` is the post with the token in 【】.

Items are numbered (b001, t001, ...), because a record id would show the provenance
(AI ids end in the generator's name). The keys go to data/annotation/blind_key.json and
tags_key.json, which annotators must not open until both have finished. ``make`` does
not overwrite annotation files that exist. The files are Excel workbooks (answer columns
shaded, with drop-down lists; instructions on a second sheet); ``score`` also reads them
as .tsv, .csv or .txt (csdetect.io.read_table), and ``to-xlsx`` turns such text tables,
with any answers already in them, into workbooks.

``score`` reads the filled files and writes results/tables/annotation_blind.json and
results/tables/annotation_tags.json (numbers only, no text): per annotator, the accuracy
of the human/AI guesses and the mean naturalness by provenance and generator; between
the first two annotators, Cohen's kappa and the plain share of agreement for each
question; for the tags, the share of ``en``/``mixed`` tags that are ordinary English
words, by provenance.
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

from csdetect.codeswitch import script_tags  # noqa: E402
from csdetect.evaluation.agreement import cohen_kappa  # noqa: E402
from csdetect.io import find_table, read_jsonl, read_table, write_xlsx  # noqa: E402

PROCESSED = REPO_ROOT / "data" / "processed"
ANNOTATION = REPO_ROOT / "data" / "annotation"
TABLES = REPO_ROOT / "results" / "tables"
SEED = 32                 # our group number
N_BLIND = 100             # posts per provenance in task 2
N_TAGS = 50               # posts per provenance in task 3
BLIND_COLUMNS = ["item", "text", "guess", "natural", "seen"]
TAG_COLUMNS = ["item", "token_index", "token", "context", "choice", "note"]
GUESSES = {"h": "human", "human": "human", "a": "ai", "ai": "ai"}
CHOICES = ("E", "N", "O")
SAVE_NOTE = "Fill only the yellow columns (each has a drop-down list where the answers are fixed). Sorting and filtering are fine. Save as .xlsx under the same name."

# How each annotation table looks in Excel (csdetect.io.write_xlsx); the instructions
# repeat docs/annotation_guidelines.md in short.
SHEETS = {
    "blind": dict(
        columns=BLIND_COLUMNS, widths={"item": 7, "text": 90, "guess": 8, "natural": 9, "seen": 7},
        wrap=("text",), answers=("guess", "natural", "seen"),
        choices={"guess": ("H", "A"), "natural": (1, 2, 3), "seen": ("x",)},
        notes=[
            "Task 2, blind test. Work alone, do not search the web for a post, and do not open blind_key.json before you have finished.",
            "guess: H if a person wrote the post, A if an AI did. Go with your first impression.",
            "natural: how natural the mixing of Chinese and English is. 1 = not natural at all; 2 = someone from another "
            "region or background could write this; 3 = I could write this myself. Rate the mixing, not the content, "
            "and whatever you guessed.",
            "seen: x if you remember the post (from screening, the pilot or our chat); it is then left out of your scores.",
            SAVE_NOTE,
        ]),
    "tags": dict(
        columns=TAG_COLUMNS,
        widths={"item": 7, "token_index": 8, "token": 16, "context": 80, "choice": 8, "note": 30},
        wrap=("context", "note"), answers=("choice", "note"), choices={"choice": CHOICES},
        notes=[
            "Task 3, language tags. One row per word that the script rule tagged as English; in the context column the word is in 【】.",
            "choice: E = an ordinary English word, however common in Chinese (ok, sorry, meeting, app, sub, Hi, the ing "
            "in 学习ing); N = a name, brand, product, title or acronym (Twitter, iPhone, NBA, Range Rover); O = something "
            "else (pinyin such as jiayou or yyds, laughter such as haha or lol, emoticons, user names, leftover code).",
            "Judge the word in its context: apple the fruit is E, Apple the company is N.",
            "note: anything unclear, or a word that was cut in the wrong place (do not change the token).",
            SAVE_NOTE,
        ]),
    "hand": dict(
        columns=["id", "text", "cs_level", "drop", "note"],
        widths={"id": 17, "text": 90, "cs_level": 9, "drop": 22, "note": 30},
        wrap=("text", "drop", "note"), answers=("cs_level", "drop", "note"), choices={"cs_level": (0, 1, 2)},
        notes=[
            "Task 1, human anchor for the level rule (optional). Do the blind test (task 2) first: four of its posts are here too.",
            "cs_level: 0 = no ordinary English word (only names, brands, acronyms, titles or links); 1 = one or two "
            "ordinary English words, each on its own; 2 = an English phrase of two or more words, or three or more "
            "English words in the post.",
            "Counts as English: ordinary words however common (ok, bye, sorry, meeting), sub, mod, edit, nationality and "
            "language words, days, months, holidays, the ing in 傻笑ing. Does not count: names of people, places, brands, "
            "products, shows and songs; acronyms (NBA, KTV); user names, links, file names; laughter (haha, lol, XD, orz); "
            "pinyin (jiayou, yyds); quoted lyrics, titles and slogans; ordinary words inside a name (Range Rover).",
            "drop: a reason if the post should not be used (mostly English; not written by a person: ads, spam, lyrics "
            "only, automatic text; mostly a quote or repost; a duplicate; impossible to understand). cs_level may then "
            "stay empty.",
            SAVE_NOTE,
        ]),
}


def sheet_path(task: str, annotator: str) -> Path:
    """Where an annotator's workbook for a task lives (the task 1 anchor sits with the final check)."""
    if task == "hand":
        return ANNOTATION / "screening" / "round4" / f"hand_{annotator}.xlsx"
    return ANNOTATION / f"{task}_{annotator}.xlsx"


def dev_posts() -> tuple[list[dict], list[dict]]:
    """Code-switched human originals and AI topic texts of the Block A dev split, in a fixed order."""
    human = [r for r in read_jsonl(PROCESSED / "block_a_dev.jsonl") if r["condition"] == "cs"]
    ai = [r for r in read_jsonl(PROCESSED / "ai_block_a_dev.jsonl")
          if r["condition"] == "cs" and r["version"] == "topic"]
    return sorted(human, key=lambda r: r["id"]), sorted(ai, key=lambda r: r["id"])


def _pick(pool: list[dict], n: int, rng: random.Random, avoid_groups: set[str]) -> list[dict]:
    """n records, from groups outside ``avoid_groups`` first."""
    pool = list(pool)
    rng.shuffle(pool)
    pool.sort(key=lambda r: r["group_id"] in avoid_groups)  # stable: keeps the shuffle within each half
    picked, groups = [], set()
    for r in pool:
        if r["group_id"] not in groups:
            picked.append(r)
            groups.add(r["group_id"])
        if len(picked) == n:
            return picked
    raise SystemExit(f"only {len(picked)} posts available, {n} needed")


def _read_filled(path: Path) -> list[dict]:
    """The filled file, however a spreadsheet program saved it (csdetect.io.read_table)."""
    return read_table(find_table(path))


def _filled(path: Path) -> bool:
    try:
        find_table(path)
        return True
    except FileNotFoundError:
        return False


def make(annotators: list[str]) -> None:
    targets = [sheet_path(task, a).with_suffix(s) for task in ("blind", "tags") for a in annotators
               for s in (".xlsx", ".tsv")]
    existing = [p.name for p in targets if p.exists()]
    if existing:
        raise SystemExit(f"not overwriting {existing}; move them away first")
    config = json.loads((REPO_ROOT / "configs" / "generation.json").read_text(encoding="utf-8"))
    rng = random.Random(SEED)
    human, ai = dev_posts()

    # Task 2: AI posts first (an even share per main generator), then human posts of other groups.
    blind, used = [], set()
    share = N_BLIND // len(config["generators"])
    for i, generator in enumerate(config["generators"]):
        n = share if i < len(config["generators"]) - 1 else N_BLIND - share * i
        picked = _pick([r for r in ai if r["meta"]["model"] == generator and r["group_id"] not in used], n, rng, used)
        blind += picked
        used |= {r["group_id"] for r in picked}
    picked = _pick([r for r in human if r["group_id"] not in used], N_BLIND, rng, used)
    blind += picked
    used |= {r["group_id"] for r in picked}
    rng.shuffle(blind)
    blind_key = {f"b{i + 1:03d}": r["id"] for i, r in enumerate(blind)}
    blind_rows = [{"item": item, "text": r["text"], "guess": "", "natural": "", "seen": ""}
                  for item, r in zip(blind_key, blind)]

    # Task 3: other posts, from other groups where possible.
    shown = {r["id"] for r in blind}
    tagged = (_pick([r for r in ai if r["id"] not in shown], N_TAGS, rng, used)
              + _pick([r for r in human if r["id"] not in shown], N_TAGS, rng, used))
    rng.shuffle(tagged)
    tags_key, tag_rows = {}, []
    for i, r in enumerate(tagged):
        item = f"t{i + 1:03d}"
        tags_key[item] = r["id"]
        tokens = r["tokens"]
        for j, tag in enumerate(script_tags(tokens)):
            if tag in ("en", "mixed"):
                tag_rows.append({"item": item, "token_index": j, "token": tokens[j],
                                 "context": _context(r["text"], tokens, j), "choice": "", "note": ""})

    ANNOTATION.mkdir(parents=True, exist_ok=True)
    for a in annotators:
        write_xlsx(sheet_path("blind", a), rows=blind_rows, **SHEETS["blind"])
        write_xlsx(sheet_path("tags", a), rows=tag_rows, **SHEETS["tags"])
    (ANNOTATION / "blind_key.json").write_text(json.dumps(blind_key, indent=1), encoding="utf-8")
    (ANNOTATION / "tags_key.json").write_text(json.dumps(tags_key, indent=1), encoding="utf-8")
    print(f"task 2: {len(blind_rows)} posts; task 3: {len(tagged)} posts, {len(tag_rows)} tokens; "
          f"files for {', '.join(annotators)} in {ANNOTATION}")


def _context(text: str, tokens: list[str], j: int) -> str:
    """The post with token j in 【】 (tokens are substrings of the text, in order)."""
    pos = 0
    for k, token in enumerate(tokens):
        start = text.find(token, pos)
        if start < 0:
            break
        if k == j:
            return text[:start] + "【" + token + "】" + text[start + len(token):]
        pos = start + len(token)
    return " ".join("【" + t + "】" if k == j else t for k, t in enumerate(tokens))


def _kappa(pairs: list[tuple]) -> dict | None:
    if not pairs:
        return None
    a, b = zip(*pairs)
    return {"kappa": round(cohen_kappa(list(a), list(b)), 4),
            "agreement": round(sum(x == y for x, y in pairs) / len(pairs), 4), "n": len(pairs)}


def annotation_posts() -> dict[str, dict]:
    """Every Block A record of the dev and test splits by id (run 2's blind test comes from test)."""
    paths = [PROCESSED / f"{prefix}_a_{split}.jsonl" for split in ("dev", "test") for prefix in ("block", "ai_block")]
    return {r["id"]: r for path in paths if path.exists() for r in read_jsonl(path)}


def run2(annotators: list[str]) -> None:
    """Run 2 (DeepSeek, 29 Nov; Lewis's decision): a new blind test of 100 human and 100
    DeepSeek code-switched posts of the test split, which no annotator has seen, and the
    tags file with its AI half replaced by the DeepSeek posts of the same groups (the answers
    on human posts are kept). The run-1 files and keys are copied to data/archive/run1_local/
    annotation/ first; a workbook open in Excel cannot be replaced, so close it before."""
    import shutil

    archive = REPO_ROOT / "data" / "archive" / "run1_local" / "annotation"
    archive.mkdir(parents=True, exist_ok=True)
    config = json.loads((REPO_ROOT / "configs" / "generation.json").read_text(encoding="utf-8"))
    for name in ("blind_key.json", "tags_key.json"):
        if (ANNOTATION / name).exists() and not (archive / name).exists():
            shutil.copy2(ANNOTATION / name, archive / name)
    for a in annotators:
        for task in ("blind", "tags"):
            path = sheet_path(task, a)
            if path.exists() and not (archive / path.name).exists():
                shutil.copy2(path, archive / path.name)
    rng = random.Random(SEED * 100 + 2)  # run 2

    # Task 2: the test split, generators of run 2 only (not the held-out texts of run 1).
    human = sorted((r for r in read_jsonl(PROCESSED / "block_a_test.jsonl") if r["condition"] == "cs"),
                   key=lambda r: r["id"])
    ai = sorted((r for r in read_jsonl(PROCESSED / "ai_block_a_test.jsonl")
                 if r["condition"] == "cs" and r["version"] == "topic" and r["meta"]["model"] in config["generators"]),
                key=lambda r: r["id"])
    blind = _pick(ai, N_BLIND, rng, set())
    used = {r["group_id"] for r in blind}
    blind += _pick([r for r in human if r["group_id"] not in used], N_BLIND, rng, used)
    rng.shuffle(blind)
    blind_key = {f"b{i + 1:03d}": r["id"] for i, r in enumerate(blind)}
    blind_rows = [{"item": item, "text": r["text"], "guess": "", "natural": "", "seen": ""}
                  for item, r in zip(blind_key, blind)]

    # Task 3: same items; an AI item becomes run 2's text of the same group (dev split).
    old_key = json.loads((archive / "tags_key.json").read_text(encoding="utf-8"))
    dev_ai = {r["group_id"]: r for r in read_jsonl(PROCESSED / "ai_block_a_dev.jsonl")
              if r["condition"] == "cs" and r["version"] == "topic" and r["meta"]["model"] in config["generators"]}
    records = annotation_posts()
    tags_key, new_ai_rows = {}, {}
    taken = {old_key[i].split(".")[0] for i in old_key} | {r["group_id"] for r in blind}
    spare = [r for g, r in sorted(dev_ai.items()) if g not in taken]
    for item, record_id in old_key.items():
        group = record_id.split(".")[0]
        if "." not in record_id:  # a human post: kept as it is
            tags_key[item] = record_id
            continue
        r = dev_ai.get(group) or spare.pop(rng.randrange(len(spare)))  # another dev group if this one failed
        tags_key[item] = r["id"]
        new_ai_rows[item] = [{"item": item, "token_index": j, "token": r["tokens"][j],
                              "context": _context(r["text"], r["tokens"], j), "choice": "", "note": ""}
                             for j, tag in enumerate(script_tags(r["tokens"])) if tag in ("en", "mixed")]
    assert all(tags_key[i] in records for i in tags_key), "a tags item has no record"

    for a in annotators:
        old_rows = _read_filled(archive / sheet_path("tags", a).name)
        rows = []
        for item in sorted(tags_key):
            rows += new_ai_rows.get(item) or [r for r in old_rows if r["item"] == item]
        write_xlsx(sheet_path("blind", a), rows=blind_rows, **SHEETS["blind"])
        write_xlsx(sheet_path("tags", a), rows=rows, **SHEETS["tags"])
        kept = sum(1 for r in rows if r["item"] not in new_ai_rows and r.get("choice"))
        print(f"{a}: new blind test ({len(blind_rows)} posts); tags: {len(rows)} tokens, "
              f"{sum(len(v) for v in new_ai_rows.values())} of them new (AI half), {kept} answers kept")
    (ANNOTATION / "blind_key.json").write_text(json.dumps(blind_key, indent=1), encoding="utf-8")
    (ANNOTATION / "tags_key.json").write_text(json.dumps(tags_key, indent=1), encoding="utf-8")


def score(annotators: list[str]) -> None:
    records = annotation_posts()

    def origin(record_id):
        r = records[record_id]
        return "human" if r["provenance"] == "human" else r["meta"]["model"]

    out = {}
    blind_key_path = ANNOTATION / "blind_key.json"
    if blind_key_path.exists():
        key = json.loads(blind_key_path.read_text(encoding="utf-8"))
        answers, result = {}, {"annotators": {}}
        for a in annotators:
            path = ANNOTATION / f"blind_{a}.tsv"
            if not _filled(path):
                continue
            answers[a] = {}
            for row in _read_filled(path):
                guess = GUESSES.get(row.get("guess", "").lower())
                natural = row.get("natural", "")
                if row.get("seen") or guess is None or natural not in ("1", "2", "3"):
                    continue
                answers[a][row["item"]] = (guess, int(natural))
            correct = Counter()
            naturalness: dict[str, list[int]] = {}
            for item, (guess, natural) in answers[a].items():
                truth = records[key[item]]["provenance"]
                correct[f"{truth}/n"] += 1
                correct[f"{truth}/correct"] += guess == truth
                naturalness.setdefault(origin(key[item]), []).append(natural)
            n = correct["human/n"] + correct["ai/n"]
            result["annotators"][a] = {
                "answered": n,
                "accuracy": round((correct["human/correct"] + correct["ai/correct"]) / n, 4) if n else None,
                "ai_taken_for_human": round(1 - correct["ai/correct"] / correct["ai/n"], 4) if correct["ai/n"] else None,
                "human_taken_for_ai": (round(1 - correct["human/correct"] / correct["human/n"], 4)
                                       if correct["human/n"] else None),
                "mean_naturalness": {k: round(sum(v) / len(v), 3) for k, v in sorted(naturalness.items())},
            }
        if len(answers) >= 2:
            a, b = list(answers)[:2]
            both = sorted(set(answers[a]) & set(answers[b]))
            result["agreement"] = {"annotators": [a, b],
                                   "guess": _kappa([(answers[a][i][0], answers[b][i][0]) for i in both]),
                                   "natural": _kappa([(answers[a][i][1], answers[b][i][1]) for i in both])}
        out["annotation_blind.json"] = result

    tags_key_path = ANNOTATION / "tags_key.json"
    if tags_key_path.exists():
        key = json.loads(tags_key_path.read_text(encoding="utf-8"))
        choices, result = {}, {"annotators": {}}
        for a in annotators:
            path = ANNOTATION / f"tags_{a}.tsv"
            if not _filled(path):
                continue
            choices[a] = {(row["item"], row["token_index"]): row.get("choice", "").upper()
                          for row in _read_filled(path) if row.get("choice", "").upper() in CHOICES}
            english = Counter()
            for (item, _), choice in choices[a].items():
                side = records[key[item]]["provenance"]
                english[f"{side}/n"] += 1
                english[f"{side}/E"] += choice == "E"
            result["annotators"][a] = {
                "tokens": sum(english[f"{s}/n"] for s in ("human", "ai")),
                "share_english": {s: round(english[f"{s}/E"] / english[f"{s}/n"], 4)
                                  for s in ("human", "ai") if english[f"{s}/n"]},
            }
        if len(choices) >= 2:
            a, b = list(choices)[:2]
            both = sorted(set(choices[a]) & set(choices[b]))
            agreed = Counter()
            for token in both:
                if choices[a][token] == choices[b][token]:
                    side = records[key[token[0]]]["provenance"]
                    agreed[f"{side}/n"] += 1
                    agreed[f"{side}/E"] += choices[a][token] == "E"
            result["agreement"] = {"annotators": [a, b], "choice": _kappa([(choices[a][t], choices[b][t]) for t in both]),
                                   "share_english_where_agreed": {s: round(agreed[f"{s}/E"] / agreed[f"{s}/n"], 4)
                                                                  for s in ("human", "ai") if agreed[f"{s}/n"]}}
        out["annotation_tags.json"] = result

    TABLES.mkdir(parents=True, exist_ok=True)
    for name, result in out.items():
        (TABLES / name).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(name, json.dumps(result, indent=2))
    if not out:
        print("no keys found: run `make` first")


def to_xlsx(annotators: list[str]) -> None:
    """Turn each annotator's text tables (tasks 2 and 3, and the task 1 anchor) into Excel
    workbooks, keeping every answer already typed in; the old file is kept as <name>.bak."""
    for a in annotators:
        for task in SHEETS:
            target = sheet_path(task, a)
            try:
                source = find_table(target.with_suffix(".tsv"))
            except FileNotFoundError:
                continue
            if source.suffix == ".xlsx":
                print(f"{target.name}: already a workbook")
                continue
            rows = read_table(source)
            write_xlsx(target, rows=rows, **SHEETS[task])
            answered = sum(1 for r in rows if any(r.get(c) for c in SHEETS[task]["answers"]))
            backup = source.with_name(source.name + ".bak")
            source.rename(backup)
            print(f"{source.name} -> {target.name}: {len(rows)} rows, {answered} with answers kept; old file now {backup.name}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("make", "score", "to-xlsx", "run2"))
    parser.add_argument("--annotators", nargs="+", required=True)
    args = parser.parse_args(argv)
    {"make": make, "score": score, "to-xlsx": to_xlsx, "run2": run2}[args.command](args.annotators)
    return 0


if __name__ == "__main__":
    sys.exit(main())
