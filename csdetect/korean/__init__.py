"""Block C: Korean-English code-switching (owner: James; docs/korean_plan.md).

Everything Korean lives in this package and in the ``scripts/ko_*.py`` scripts, so that
the Chinese pipeline (Blocks A and B, v2) is untouched:

* ``loaders``  BEEP!, NSMC and KOTE comments as posts
* ``rule``     the code-switching level rule for Korean, the Block C filters and ``prepare_post``
* ``prompts``  the Korean generation prompts (version k1) and platform names
* ``clean``    cleaning and checks of Korean model outputs (delete, never edit)

The Chinese rules are reused wherever they carry over (normalize, tokenize, the English
word test, the script tags); only what differs for Korean is written here.
"""
