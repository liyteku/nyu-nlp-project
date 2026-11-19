"""Check data files against the shared format and show where each text switches.

Usage (from the repository root):

    python scripts/check_samples.py                          # data/samples/sample.jsonl
    python scripts/check_samples.py data/processed/block_a.jsonl

For each file this
  1. validates every record and every group (docs/data_format.md);
  2. tokenizes texts that have no ``tokens`` and tags each token with the
     script rule (unless the record stores ``lang_tags``);
  3. prints each text's switch points and marks texts that do not fit their
     ``condition``: code-switched texts that never switch, and monolingual
     texts that contain English.
It exits with status 1 if any record is invalid.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from csdetect.codeswitch import has_switch, script_tags, switch_points, switch_rate  # noqa: E402
from csdetect.data.tokenizer import tokenize  # noqa: E402
from csdetect.io import read_jsonl  # noqa: E402
from csdetect.schema import validate_records  # noqa: E402

DEFAULT_FILE = REPO_ROOT / "data" / "samples" / "sample.jsonl"


def condition_note(record: dict, tags: list[str]) -> str:
    """Say what is wrong when a text does not fit its ``condition``."""
    if record["condition"] == "cs" and not has_switch(tags):
        if record["provenance"] == "ai":
            return "  <- never switches: reject this output"
        return "  <- never switches: check the screening"
    if record["condition"] == "mono" and any(tag in ("en", "mixed") for tag in tags):
        return "  <- has English: not monolingual"
    return ""


def check_file(path: Path) -> bool:
    """Print a report for one file; return True if every record is valid."""
    try:
        records = read_jsonl(path)
    except (OSError, ValueError) as err:
        print(f"== {path}\n  ERROR  {err}")
        return False
    print(f"== {path} ({len(records)} records)")
    problems = validate_records(records, check_groups=True)
    if problems:
        for problem in problems:
            print(f"  INVALID  {problem}")
        return False

    print(f"  {'id':<30} {'block':<5} {'cond':<4} {'prov':<5} {'version':<12} {'switches':>8} {'rate':>5}")
    rates = defaultdict(list)
    flagged = 0
    for record in records:
        tokens = record.get("tokens") or tokenize(record["text"])
        tags = record.get("lang_tags") or script_tags(tokens)
        rate = switch_rate(tags)
        rates[(record["block"], record["condition"], record["provenance"])].append(rate)
        note = condition_note(record, tags)
        flagged += bool(note)
        print(
            f"  {record['id']:<30} {record['block']:<5} {record['condition']:<4} "
            f"{record['provenance']:<5} {record['version']:<12} "
            f"{len(switch_points(tags)):>8} {rate:>5.2f}{note}"
        )

    print("  mean switch rate by block, condition and provenance:")
    for (block, condition, provenance), values in sorted(rates.items()):
        print(f"    {block}  {condition:<4} {provenance:<5} {sum(values) / len(values):.2f}  (n={len(values)})")
    if flagged:
        print(f"  {flagged} text(s) do not fit their condition (marked above)")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", type=Path, default=[DEFAULT_FILE])
    args = parser.parse_args(argv)
    results = [check_file(path) for path in args.files]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
