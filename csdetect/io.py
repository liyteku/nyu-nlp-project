"""Read and write JSONL files: one JSON record per line (see docs/data_format.md).
Also read the tables that annotators fill in (``read_table``)."""

from __future__ import annotations

import codecs
import csv
import io
import json
from pathlib import Path
from typing import Iterable

TABLE_SUFFIXES = (".xlsx", ".tsv", ".txt", ".csv")


def find_table(path: str | Path) -> Path:
    """The newest of ``path`` and the same name with another table suffix (.xlsx, .tsv, .txt,
    .csv), since an annotator may work in Excel or save under another suffix;
    FileNotFoundError if there is none."""
    path = Path(path)
    candidates = [c for c in [path] + [path.with_suffix(s) for s in TABLE_SUFFIXES if s != path.suffix]
                  if c.exists()]
    if not candidates:
        raise FileNotFoundError(f"{path} (also tried the suffixes {', '.join(TABLE_SUFFIXES)})")
    return max(candidates, key=lambda c: c.stat().st_mtime)


def _cell_text(value) -> str:
    """A cell value as the text an annotator typed: 3.0 becomes "3", an empty cell ""."""
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _read_xlsx(path: Path) -> list[dict]:
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = workbook.worksheets[0].iter_rows(values_only=True)
        header = [_cell_text(h) for h in next(rows, ())]
        out = []
        for values in rows:
            if values is None or all(v is None for v in values):
                continue
            out.append({h: (_cell_text(values[i]) if i < len(values) else "") for i, h in enumerate(header) if h})
        return out
    finally:
        workbook.close()


def _xlsx_value(value):
    """Short numbers (answers such as 1-3, token indices) go in as numbers, so that Excel's
    drop-down lists accept them; everything else as text."""
    if isinstance(value, str) and value.isdigit() and len(value) <= 4:
        return int(value)
    return value


def _text_lines(text: str, width: float) -> int:
    """About how many lines ``text`` takes in a wrapped column ``width`` characters wide
    (a Chinese character is about two Latin characters wide)."""
    units = sum(2.0 if ord(ch) > 0x2E80 else 1.1 for ch in str(text))
    return max(1, int(units // max(1.0, width - 2)) + 1)


def write_xlsx(path: str | Path, columns: list[str], rows: list[dict], *, widths: dict | None = None,
               wrap: tuple = (), answers: tuple = (), choices: dict | None = None,
               notes: list[str] | None = None) -> None:
    """An Excel workbook for an annotator. The first sheet holds the rows: the header row is
    frozen and filterable, long ``wrap`` columns wrap, the ``answers`` columns are shaded,
    and a column in ``choices`` gets a drop-down list of its allowed values. ``notes``, if
    given, go to a second sheet, one line per row. ``read_table`` reads the first sheet back."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    widths, choices = widths or {}, choices or {}
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "annotate"
    sheet.append(list(columns))
    for row in rows:
        sheet.append([_xlsx_value(row.get(c, "")) for c in columns])
    last = len(rows) + 1
    header_fill, answer_fill = PatternFill("solid", fgColor="D9D9D9"), PatternFill("solid", fgColor="FFF2CC")
    for j, column in enumerate(columns, start=1):
        letter = get_column_letter(j)
        sheet.column_dimensions[letter].width = widths.get(column, 12)
        head = sheet.cell(row=1, column=j)
        head.font, head.fill = Font(bold=True), header_fill
        for i in range(2, last + 1):
            cell = sheet.cell(row=i, column=j)
            cell.alignment = Alignment(wrap_text=column in wrap, vertical="top")
            if column in answers:
                cell.fill = answer_fill
        if column in choices:
            listed = ",".join(str(v) for v in choices[column])
            check = DataValidation(type="list", formula1=f'"{listed}"', allow_blank=True, showErrorMessage=True,
                                   errorTitle="Not an allowed value", error=f"Choose one of: {listed}")
            sheet.add_data_validation(check)
            check.add(f"{letter}2:{letter}{last}")
    for i, row in enumerate(rows, start=2):
        lines = max([_text_lines(row.get(c, ""), widths.get(c, 12)) for c in wrap] or [1])
        sheet.row_dimensions[i].height = 15 * lines + 3
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{last}"
    if notes:
        info = workbook.create_sheet("instructions")
        info.column_dimensions["A"].width = 120
        for line in notes:
            info.append([line])
            info.cell(row=info.max_row, column=1).alignment = Alignment(wrap_text=True, vertical="top")
    workbook.save(path)


def read_table(path: str | Path) -> list[dict]:
    """The rows of an annotation table with a header line, as dicts of strings.

    An .xlsx workbook is read from its first sheet (``write_xlsx``). Text tables are
    filled in Excel, WPS or a text editor, which save them in
    different ways, so the encoding is guessed (UTF-8 with or without a byte-order mark,
    UTF-16 with one, else GB18030, the Windows encoding for Chinese) and so is the
    delimiter (a tab if the header line has one, else a comma). Values are stripped of
    surrounding spaces; empty and missing cells are "".
    """
    if Path(path).suffix.lower() == ".xlsx":
        return _read_xlsx(Path(path))
    raw = Path(path).read_bytes()
    if raw.startswith(codecs.BOM_UTF8):
        text = raw[len(codecs.BOM_UTF8):].decode("utf-8")
    elif raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        text = raw.decode("utf-16")
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("gb18030")
    header = text.split("\n", 1)[0]
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter="\t" if "\t" in header else ",")
    return [{k.strip(): (v or "").strip() for k, v in row.items() if isinstance(k, str)} for row in reader]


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
