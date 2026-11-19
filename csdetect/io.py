"""Read and write JSONL files: one JSON record per line (see docs/data_format.md)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def read_jsonl(path: str | Path) -> list[dict]:
    """Return all records in a JSONL file, skipping blank lines."""
    records = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as err:
                raise ValueError(f"{path}, line {line_no}: invalid JSON ({err})") from err
    return records


def write_jsonl(records: Iterable[dict], path: str | Path) -> int:
    """Write records to a JSONL file (UTF-8, non-ASCII kept readable).

    Creates parent folders if needed and returns the number of records written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count
