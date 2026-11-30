"""The paper compiles only if every number macro it uses is defined (paper/numbers.tex is
written by scripts/paper_numbers.py), and every table it inputs exists."""

import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"
DEFINE = re.compile(r"\\newcommand\{\\([A-Za-z]+)\}")
LATEX_COMMANDS = {"And", "AND", "IfFontExistsTF"}  # from acl.sty and fontspec


def test_every_capitalized_macro_is_defined():
    tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    defined = set(DEFINE.findall((PAPER / "numbers.tex").read_text(encoding="utf-8"))) | set(DEFINE.findall(tex))
    used = set(re.findall(r"\\([A-Z][A-Za-z]*)", tex))
    assert sorted(used - defined - LATEX_COMMANDS) == []


def test_every_input_table_exists():
    tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    for name in re.findall(r"\\input\{(tables/[^}]+)\}", tex):
        assert (PAPER / f"{name}.tex").exists(), name


def test_every_citation_is_in_the_bibliography():
    tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    bib = (PAPER / "custom.bib").read_text(encoding="utf-8")
    entries = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    cited = {key.strip() for keys in re.findall(r"\\cite[pt]?\*?\{([^}]+)\}", tex) for key in keys.split(",")}
    assert sorted(cited - entries) == []


def test_every_input_figure_exists():
    tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    for name in re.findall(r"\\input\{(figures/[^}]+)\}", tex):
        assert (PAPER / f"{name}.tex").exists(), name
