"""Two more corpora for the detector lab (29 Nov; Lewis's choice), read from files he downloaded:

  data/raw/rednote_vibe/training_set_human.jsonl   RedNote-Vibe (Xiaohongshu notes; CC BY-NC 4.0):
  data/raw/rednote_vibe/training_set_aigc.jsonl    51,878 human notes from 2020-2022 and 7,254
                                                   notes by 17 LLMs of 6 families
  data/raw/dmsc_v2/DMSC.csv                        Douban Movie Short Comments v2 (Kaggle, CC0):
                                                   human short reviews from before 2019

    python scripts/extra_corpora.py rednote    # -> data/processed/extra/rednote_{human,ai}.jsonl
    python scripts/extra_corpora.py dmsc       # -> data/processed/extra/dmsc_human.jsonl

Every text goes through the same normalize, level rule and filters as Block A
(csdetect.data.blocks.prepare_post) and must not repeat a text already in our data. Only the
text, its date and (RedNote) the note's domain and the AI note's model are kept: no user
names, titles or counts. Provenance comes from the file a text is in.

RedNote notes are longer than our posts (15-200 characters), so every note, human or AI, is
cut the same way: into paragraphs (line breaks, tabs or runs of spaces: the human export
separates paragraphs with spaces), over-long paragraphs into sentences, and consecutive
pieces are joined until a chunk has at least MIN_CHUNK characters (never more than 200). The
first MAX_CHUNKS usable chunks of a note are kept. Xiaohongshu topic tags ("#流浪狗[话题]#")
are removed on both sides; a chunk that still holds a "#" is dropped, because an open tag run
("#懒人早餐 #营养早餐") cannot be told apart from the sentence reliably. Human notes must be
dated before 30 Nov 2022 (all are: 2020-2022).

RedNote splits are drawn by note, so the chunks of a note stay together: human notes and the
AI notes of the families we may train on go 40% train, 30% dev, 30% test; the AI notes of
HELD_OUT_FAMILIES (Claude, Gemini) are never trained on and go half dev, half test. dev is for
the detector lab; test is read once, by the final run of the chosen detector.

DMSC has human reviews only, so it is for evaluation only (how often bilingual human
reviewers are flagged): training on it without AI reviews of the same genre would teach the
detector that a movie review is human. N_DMSC code-switched reviews and as many
length-matched Chinese-only ones are kept, half dev and half test.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from csdetect.data.blocks import MAX_CHARS, length_matched_sample, prepare_post  # noqa: E402
from csdetect.data.normalize import normalize  # noqa: E402
from csdetect.io import write_jsonl  # noqa: E402
from extra_pool import existing_texts  # noqa: E402

RAW = REPO_ROOT / "data" / "raw"
EXTRA = REPO_ROOT / "data" / "processed" / "extra"
CUTOFF = "2022-11-30"
SEED = 2031
MIN_CHUNK = 50          # a chunk is closed once it has this many normalized characters
MAX_CHUNKS = 2          # usable chunks kept per note
HELD_OUT_FAMILIES = ("anthropic", "gemini")
HUMAN_CHUNKS = {"train": 8000, "dev": 4000, "test": 4000}   # enough human chunks per split
N_DMSC = 4000           # code-switched reviews kept (and as many Chinese-only ones)
DMSC_POOL = 60000       # Chinese-only reviews sampled (reservoir) before length matching

PARAGRAPH = re.compile(r"\n|\t|[ 　]{2,}")
SENTENCE_END = re.compile(r"(?<=[。！？!?；;])")
XHS_TOPIC = re.compile(r"#[^#\n]{1,40}?\[话题\]#?")
LATIN = re.compile(r"[A-Za-z]")


def split_of(key: str, held_out: bool = False) -> str:
    """The split of a note (or review) by a hash of its key: 40/30/30 train/dev/test,
    or 50/50 dev/test for texts that are never trained on."""
    bucket = int(hashlib.sha256(f"{SEED}:{key}".encode("utf-8")).hexdigest(), 16) % 10
    if held_out:
        return "dev" if bucket < 5 else "test"
    return "train" if bucket < 4 else "dev" if bucket < 7 else "test"


def chunks(content: str):
    """Yield the chunks of a note, in order (see the module docstring)."""
    content = XHS_TOPIC.sub(" ", content.replace("\r", "\n"))
    units = []
    for piece in PARAGRAPH.split(content):
        piece = piece.strip()
        if not any(ch.isalnum() for ch in piece):   # "-", "•" and other separator lines
            continue
        if len(normalize(piece)) <= MAX_CHARS:
            units.append(piece)
        else:
            units.extend(s.strip() for s in SENTENCE_END.split(piece) if s.strip())
    current = ""
    for unit in units:
        joined = f"{current} {unit}" if current else unit
        if current and len(normalize(joined)) > MAX_CHARS:
            yield current
            joined = unit
        current = joined
        if len(normalize(current)) >= MIN_CHUNK:
            yield current
            current = ""
    if current:
        yield current


def _record(p: dict, group: str, provenance: str, split: str, meta: dict | None = None,
            generator: str | None = None) -> dict:
    """A record in our schema (csdetect/schema.py): a human chunk is an original (its own group;
    the note it comes from is in meta["note"]); an AI chunk is a topic text of its note."""
    record = {"id": p["id"], "group_id": group, "block": "A", "source": p["source"], "pair": "zh-en",
              "provenance": provenance, "condition": "cs" if p["level"] >= 1 else "mono", "cs_level": p["level"],
              "version": "original" if provenance == "human" else "topic", "split": split, "date": p["date"],
              "text": p["text"], "tokens": p["tokens"]}
    if generator:
        record["generator"] = generator
    if meta:
        record["meta"] = meta
    return record


def _note_records(note_id: str, content: str, date: str, provenance: str, split: str, meta: dict,
                  seen: set, dropped: Counter) -> list[dict]:
    records = []
    for j, chunk in enumerate(chunks(content)):
        p = prepare_post({"id": f"{note_id}-{j}", "source": "rednote_vibe", "pair": "zh-en", "date": date,
                          "raw": chunk})
        reason = ("hashtag" if "#" in chunk else p["reasons"][0] if p["reasons"]
                  else "repeat" if p["text"] in seen else None)
        if reason:
            dropped[reason] += 1
            continue
        seen.add(p["text"])
        if provenance == "human":
            records.append(_record(p, p["id"], "human", split, dict(meta, note=note_id)))
        else:
            records.append(_record(p, note_id, "ai", split, meta, generator=meta["model"]))
        if len(records) == MAX_CHUNKS:
            break
    return records


def cmd_rednote(args) -> None:
    folder = RAW / "rednote_vibe"
    seen = existing_texts()
    summary = {}

    # AI notes: all of them.
    ai, dropped = [], Counter()
    with open(folder / "training_set_aigc.jsonl", encoding="utf-8") as f:
        notes = [json.loads(line) for line in f if line.strip()]
    for i, note in enumerate(notes):
        family = note.get("model_family")
        split = split_of(f"ai-{i}", held_out=family in HELD_OUT_FAMILIES)
        meta = {"model": note.get("model"), "model_family": family, "domain": note.get("domain"),
                "step": "rednote_vibe"}
        ai += _note_records(f"rednote-a{i:05d}", note.get("note_content") or "", "2025", "ai", split, meta,
                            seen, dropped)
    write_jsonl(ai, EXTRA / "rednote_ai.jsonl")
    summary["ai"] = {"notes": len(notes), "texts": len(ai), "dropped": dict(dropped),
                     "by_split": dict(Counter(r["split"] for r in ai)),
                     "code_switched": sum(r["condition"] == "cs" for r in ai),
                     "by_model": dict(Counter(r["meta"]["model"] for r in ai).most_common())}

    # Human notes: in a seeded random order, until each split has its chunks.
    human, dropped, too_late = [], Counter(), 0
    with open(folder / "training_set_human.jsonl", encoding="utf-8") as f:
        notes = [json.loads(line) for line in f if line.strip()]
    order = list(range(len(notes)))
    random.Random(SEED).shuffle(order)
    have = Counter()
    for i in order:
        note = notes[i]
        stamp = str(note.get("local_time") or "")
        if len(stamp) < 8 or f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}" >= CUTOFF:
            too_late += 1
            continue
        split = split_of(f"human-{note.get('note_id') or i}")
        if have[split] >= HUMAN_CHUNKS[split]:
            if all(have[s] >= n for s, n in HUMAN_CHUNKS.items()):
                break
            continue
        records = _note_records(f"rednote-h{i:05d}", note.get("desc") or note.get("note_content") or "",
                                f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}", "human", split,
                                {"domain": note.get("domain")}, seen, dropped)
        human += records
        have[split] += len(records)
    write_jsonl(human, EXTRA / "rednote_human.jsonl")
    summary["human"] = {"notes": len(notes), "dated_too_late": too_late, "texts": len(human),
                        "dropped": dict(dropped), "by_split": dict(Counter(r["split"] for r in human)),
                        "code_switched": sum(r["condition"] == "cs" for r in human)}
    for side, records in (("human", human), ("ai", ai)):
        lengths = sorted(len(r["text"]) for r in records)
        if lengths:
            summary[side]["length_quartiles"] = [lengths[int(q * (len(lengths) - 1))] for q in (0, .25, .5, .75, 1)]
    (EXTRA / "rednote_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def cmd_dmsc(args) -> None:
    rng = random.Random(SEED)
    latin, pool, rows, other_rows = [], [], 0, 0
    with open(RAW / "dmsc_v2" / "DMSC.csv", encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            rows += 1
            date, text = (row.get("Date") or "")[:10], (row.get("Comment") or "").strip()
            if not text or len(date) < 7 or date >= CUTOFF:
                continue
            item = (i, date, text)
            if LATIN.search(text):
                latin.append(item)
                continue
            other_rows += 1          # reservoir sample of the Chinese-only reviews
            if len(pool) < DMSC_POOL:
                pool.append(item)
            else:
                k = rng.randrange(other_rows)
                if k < DMSC_POOL:
                    pool[k] = item
    rng.shuffle(latin)
    rng.shuffle(pool)
    seen = existing_texts()
    dropped = Counter()

    def usable(items, want, keep):
        out = []
        for i, date, text in items:
            p = prepare_post({"id": f"dmsc-{i:07d}", "source": "dmsc_v2", "pair": "zh-en", "date": date,
                              "raw": text})
            reason = p["reasons"][0] if p["reasons"] else "repeat" if p["text"] in seen else None
            if reason or not keep(p):
                dropped[reason or "level"] += 1
                continue
            seen.add(p["text"])
            out.append(p)
            if len(out) == want:
                break
        return out

    cs = usable(latin, N_DMSC, lambda p: p["level"] >= 1)
    mono_pool = usable(pool, len(pool), lambda p: not p["has_latin"])
    mono = length_matched_sample([{"source": p["source"], "text": p["text"]} for p in cs], mono_pool, seed=SEED)
    records = [_record(p, p["id"], "human", split_of(p["id"], held_out=True))
               for p in sorted(cs + mono, key=lambda p: p["id"])]
    write_jsonl(records, EXTRA / "dmsc_human.jsonl")
    summary = {"rows": rows, "with_latin_letters": len(latin), "chinese_only_rows": other_rows,
               "chinese_only_sampled": len(pool), "code_switched": len(cs), "chinese_only_usable": len(mono_pool),
               "kept": len(records), "dropped": dict(dropped),
               "by_split": dict(Counter((r["split"], r["condition"]) for r in records).most_common())}
    summary["by_split"] = {f"{s}/{c}": n for (s, c), n in summary["by_split"].items()}
    (EXTRA / "dmsc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("rednote", "dmsc"))
    args = parser.parse_args(argv)
    {"rednote": cmd_rednote, "dmsc": cmd_dmsc}[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
