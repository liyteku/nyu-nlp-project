"""Keep the documents in step with the repository."""

import re
from pathlib import Path

from csdetect.schema import OPTIONAL_FIELDS, REQUIRED_FIELDS

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\]\(([^)#\s]+)(#[^)\s]*)?\)")
CODE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)  # code is not a link, e.g. `[text](url)`


def markdown_files():
    """The repository's own documents: not the virtual environment, and not the local, git-ignored
    archive of earlier runs and retired files (data/archive/), whose links point to where files were."""
    def ours(p):
        rel = p.relative_to(ROOT).parts
        return ".venv" not in rel and "node_modules" not in rel and rel[:2] != ("data", "archive")
    return [p for p in ROOT.rglob("*.md") if ours(p)]


def test_relative_links_point_to_existing_files():
    broken = []
    for doc in markdown_files():
        for target, _anchor in LINK.findall(CODE.sub("", doc.read_text(encoding="utf-8"))):
            if "://" in target or target.startswith("mailto:"):
                continue
            if not (doc.parent / target).exists():
                broken.append(f"{doc.relative_to(ROOT)} -> {target}")
    assert broken == []


def test_data_format_lists_every_field():
    text = (ROOT / "docs" / "data_format.md").read_text(encoding="utf-8")
    missing = [field for field in REQUIRED_FIELDS + OPTIONAL_FIELDS if f"| `{field}` |" not in text]
    assert missing == []


def test_data_format_example_is_from_the_sample_file():
    text = (ROOT / "docs" / "data_format.md").read_text(encoding="utf-8")
    sample = (ROOT / "data" / "samples" / "sample.jsonl").read_text(encoding="utf-8").splitlines()
    example = text.split("```json\n", 1)[1].split("\n```", 1)[0].splitlines()
    assert example == sample[: len(example)]
