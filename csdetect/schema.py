"""Check that records follow the shared format in docs/data_format.md.

Two fields must never be confused:

* ``provenance`` ("human" or "ai") is the answer key. It is written once,
  when the data is built, from where the text came from: a public corpus
  older than ChatGPT, or our own generation log. No model, rule or
  annotator decides it.
* ``lang_tags`` are per-token language tags from the script rule in
  ``csdetect.codeswitch``. They are only used to compute features.

A detector may read only what ``detector_input`` returns.
"""

from __future__ import annotations

import re
from typing import Iterable

from csdetect.codeswitch import TAGS

REQUIRED_FIELDS = (
    "id", "group_id", "block", "pair", "source",
    "provenance", "condition", "version", "date", "text",
)
OPTIONAL_FIELDS = ("generator", "cs_level", "split", "text_raw", "tokens", "lang_tags", "meta")

BLOCKS = ("A", "B", "C")
PAIRS = ("zh-en", "ko-en")
PROVENANCES = ("human", "ai")
CONDITIONS = ("cs", "mono")
HUMAN_VERSIONS = ("original", "translation", "control")
AI_VERSIONS = ("topic", "paraphrase", "mono_rewrite")
MONO_ONLY_VERSIONS = ("translation", "control", "mono_rewrite")
CS_LEVELS = (0, 1, 2)
SPLITS = ("train", "dev", "test")
BLOCKS_WITHOUT_TRAIN = ("B", "C")

# ChatGPT was released on 30 November 2022; human text must be older.
HUMAN_CUTOFF = "2022-11-30"

# The only fields a detector may read. Ids are left out on purpose: an id
# such as "weibo-000123.topic.gpt" would give the answer away.
DETECTOR_INPUT_FIELDS = ("text", "tokens", "pair")

_DATE = re.compile(r"^\d{4}(-(0[1-9]|1[0-2])(-(0[1-9]|[12]\d|3[01]))?)?$")


def detector_input(record: dict) -> dict:
    """Return the part of a record that a detector may read: the text
    (and its tokens and language pair), never the provenance."""
    return {field: record[field] for field in DETECTOR_INPUT_FIELDS if field in record}


def validate_record(record: dict) -> list[str]:
    """Return a list of problems with one record (empty list = valid)."""
    if not isinstance(record, dict):
        return ["record must be a JSON object"]
    problems = []
    for field in REQUIRED_FIELDS:
        if field not in record:
            problems.append(f"missing field '{field}'")
        elif not isinstance(record[field], str) or not record[field]:
            problems.append(f"'{field}' must be a non-empty string")
    unknown = set(record) - set(REQUIRED_FIELDS) - set(OPTIONAL_FIELDS)
    if unknown:
        problems.append(
            f"unknown fields {sorted(unknown)}: put extra information in 'meta', or add the "
            "field to docs/data_format.md and OPTIONAL_FIELDS in csdetect/schema.py"
        )
    for field, allowed in (
        ("block", BLOCKS), ("pair", PAIRS), ("provenance", PROVENANCES), ("condition", CONDITIONS),
    ):
        if field in record and record[field] not in allowed:
            problems.append(f"'{field}' must be one of {allowed}")

    provenance, version = record.get("provenance"), record.get("version")
    generator = record.get("generator")
    if provenance == "human":
        if "version" in record and version not in HUMAN_VERSIONS:
            problems.append(f"human records need 'version' in {HUMAN_VERSIONS}")
        if generator is not None:
            problems.append("human records must not have a 'generator'")
    if provenance == "ai":
        if "version" in record and version not in AI_VERSIONS:
            problems.append(f"AI records need 'version' in {AI_VERSIONS}")
        if not (isinstance(generator, str) and generator):
            problems.append("AI records need 'generator' (the exact model name)")
    if "id" in record and "group_id" in record:
        is_original = record["id"] == record["group_id"]
        if version == "original" and not is_original:
            problems.append("an original post needs 'group_id' equal to its own 'id'")
        if version in HUMAN_VERSIONS + AI_VERSIONS and version != "original" and is_original:
            problems.append("'group_id' must be the id of the original human post, not this record's id")
    if version in MONO_ONLY_VERSIONS and record.get("condition") == "cs":
        problems.append(f"version '{version}' is a monolingual text: 'condition' must be 'mono'")

    date = record.get("date")
    if isinstance(date, str) and date:
        if not _DATE.match(date):
            problems.append("'date' must look like YYYY, YYYY-MM or YYYY-MM-DD")
        elif provenance == "human" and _latest_day(date) >= HUMAN_CUTOFF:
            problems.append(
                f"human text must be dated before {HUMAN_CUTOFF} (ChatGPT's release); "
                f"'{date}' could be later"
            )

    level = record.get("cs_level")
    if level is not None:
        if isinstance(level, bool) or level not in CS_LEVELS:
            problems.append(f"'cs_level' must be one of {CS_LEVELS}")
        elif (level == 0) == (record.get("condition") == "cs"):
            problems.append("'cs_level' 0 goes with condition 'mono', levels 1 and 2 with 'cs'")

    split = record.get("split")
    if split is not None:
        if split not in SPLITS:
            problems.append(f"'split' must be one of {SPLITS}")
        elif split == "train" and record.get("block") in BLOCKS_WITHOUT_TRAIN:
            problems.append(f"blocks {BLOCKS_WITHOUT_TRAIN} have no training part: use 'dev' or 'test'")

    tokens, tags = record.get("tokens"), record.get("lang_tags")
    tokens_ok = isinstance(tokens, list) and all(isinstance(t, str) and t for t in tokens)
    if tokens is not None and not tokens_ok:
        problems.append("'tokens' must be a list of non-empty strings")
    if tags is not None:
        if tokens is None:
            problems.append("'lang_tags' needs 'tokens'")
        elif tokens_ok:
            if not isinstance(tags, list) or len(tags) != len(tokens):
                problems.append("'lang_tags' must be a list with one tag per token")
            else:
                bad = sorted({str(t) for t in tags if t not in TAGS})
                if bad:
                    problems.append(f"unknown language tags {bad}; allowed: {TAGS}")

    if "text_raw" in record and not (isinstance(record["text_raw"], str) and record["text_raw"]):
        problems.append("'text_raw' must be a non-empty string")
    if "meta" in record and not isinstance(record["meta"], dict):
        problems.append("'meta' must be a JSON object")
    return problems


def validate_records(records: Iterable[dict], check_groups: bool = False) -> list[str]:
    """Check a collection of records; each problem starts with the record id.

    Always checks that ids are unique. With ``check_groups=True`` it also
    checks the groups: every ``group_id`` must be the id of an original
    human post in the same collection, and every text made from that post
    must share its block, pair, source and split. This is what keeps a
    human post and everything derived from it on one side of a split.
    """
    records = list(records)
    problems = []
    seen = set()
    originals = {
        r["id"]: r
        for r in records
        if isinstance(r, dict)
        and r.get("provenance") == "human"
        and r.get("version") == "original"
        and isinstance(r.get("id"), str)
    }
    for n, record in enumerate(records, start=1):
        rid = record.get("id") if isinstance(record, dict) else None
        if not isinstance(rid, str) or not rid:
            rid = f"<record {n}>"
        elif rid in seen:
            problems.append(f"{rid}: duplicate id")
        seen.add(rid)
        problems.extend(f"{rid}: {p}" for p in validate_record(record))
        if not check_groups or not isinstance(record, dict):
            continue
        group_id = record.get("group_id")
        if not isinstance(group_id, str) or not group_id:
            continue
        original = originals.get(group_id)
        if original is None:
            problems.append(
                f"{rid}: group_id '{group_id}' is not the id of an original human post in this collection"
            )
            continue
        if original is record:
            continue
        for field in ("block", "pair", "source", "split"):
            if record.get(field) != original.get(field):
                problems.append(
                    f"{rid}: '{field}' differs from its group's original post '{group_id}' "
                    "(a group shares block, pair, source and split)"
                )
        if record.get("version") in ("topic", "paraphrase") and record.get("condition") != original.get("condition"):
            problems.append(
                f"{rid}: version '{record.get('version')}' must have the same 'condition' as the original post"
            )
    return problems


def _latest_day(date: str) -> str:
    """Latest day a partial date could mean: "2019" -> "2019-12-31"."""
    if len(date) == 4:
        return date + "-12-31"
    if len(date) == 7:
        return date + "-31"
    return date
