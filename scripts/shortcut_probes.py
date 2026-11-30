"""How much of the human/AI difference is format: the shortcut probes on three versions of the text.

    python scripts/shortcut_probes.py                            # all main generators
    python scripts/shortcut_probes.py --generators qwen3.5-4b    # the first run (26 Nov): Qwen only

docs/research_plan.md, section 10. The three probes (length only, format counts only,
English share only) and the n-gram detector G1 are trained on the Block A train split and
scored on the Block A dev split, as in scripts/our_detector.py, on three versions of every
text:

    raw              before normalize (as stored in ``text_raw``: links and mentions replaced)
    no_typography    normalize without its typography step: the version that the first
                     probe run saw, before the step was added on 26 November 2026
    normalized       the text that every detector sees

Human texts are normalized again from the source files and AI texts from the cleaned model
replies in the generation pass files, so the comparison does not depend on stored copies.
Only the train and dev splits are read. Results go to results/tables/shortcut_probes.json,
or shortcut_probes_<generators>.json when ``--generators`` keeps only some AI texts.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import our_detector as od  # noqa: E402  (scripts/ is on the path when this file runs as a script)
from generate_local import load_pass, pass_path  # noqa: E402

from csdetect.codeswitch import script_tags  # noqa: E402
from csdetect.data.normalize import normalize  # noqa: E402
from csdetect.detector.features import probe_features  # noqa: E402
from csdetect.data.prepared import RAW_DIR, load_posts  # noqa: E402
from csdetect.data.tokenizer import tokenize  # noqa: E402
from csdetect.evaluation.metrics import auroc  # noqa: E402

VARIANTS = ("raw", "no_typography", "normalized")
CONFIGS = ("probe_length", "probe_format", "probe_english_share", "G1")


def source_texts(records: list[dict]) -> dict[str, str]:
    """The text before normalize: the source post for a human record, the cleaned reply for an AI one."""
    human = {p["id"]: p["raw"] for p in load_posts(RAW_DIR)}
    passes: dict = {}
    out = {}
    for r in records:
        if r["provenance"] == "human":
            out[r["id"]] = human[r["id"]]
            continue
        key = (r["meta"]["step"], r["meta"]["model"])
        if key not in passes:
            passes[key] = load_pass(pass_path("A", *key))
        out[r["id"]] = passes[key][r["group_id"]]["raw"]
    return out


def format_features_alone(records: list[dict], k: int = 8) -> list[list]:
    """The k format-probe features that separate best on their own: [name, AUROC] (above 0.5: higher for AI)."""
    rows = [probe_features(r["text"], r["tokens"], script_tags(r["tokens"]), "format") for r in records]
    labels = [r["provenance"] for r in records]
    values = {name: auroc([row[name] for row in rows], labels) for name in rows[0]}
    best = sorted(values, key=lambda n: -abs(values[n] - 0.5))[:k]
    return [[name, round(values[name], 4)] for name in best]


def length_features_alone(records: list[dict]) -> dict:
    """AUROC of characters, tokens and characters per token alone (above 0.5: higher for AI), overall
    and per generator: separates a length difference from a difference in word length."""
    out = {}
    generators = sorted({r["meta"]["model"] for r in records if r["provenance"] == "ai"})
    for g in ["all", *generators]:
        sub = [r for r in records if r["provenance"] == "human" or g == "all" or r["meta"]["model"] == g]
        labels = [r["provenance"] for r in sub]
        out[g] = {"chars": round(auroc([len(r["text"]) for r in sub], labels), 4),
                  "tokens": round(auroc([len(r["tokens"]) for r in sub], labels), 4),
                  "chars_per_token": round(auroc([len(r["text"]) / max(1, len(r["tokens"])) for r in sub], labels), 4)}
    return out


def with_text(records: list[dict], texts: dict[str, str]) -> list[dict]:
    return [{**r, "text": texts[r["id"]], "tokens": tokenize(texts[r["id"]])} for r in records]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--generators", nargs="+", help="keep only the AI texts of these generators")
    args = parser.parse_args(argv)

    def keep(r):
        return r["provenance"] == "human" or not args.generators or r["meta"]["model"] in args.generators

    train = [r for r in od.training_set(od.load("train")) if keep(r)]
    dev_all = od.load("dev")
    dev_cs = [r for r in od.training_set(dev_all) if keep(r)]
    dev_mono = [r for r in dev_all if r["block"] == "A" and r["condition"] == "mono" and keep(r)
                and (r["version"] == "original" or r["meta"]["model"] != od.HELD_OUT)]
    everything = train + dev_cs + dev_mono
    sources = source_texts(everything)

    no_typo = {r["id"]: normalize(sources[r["id"]], typography=False) for r in everything}
    current = {r["id"]: normalize(sources[r["id"]]) for r in everything}
    stale = sum(current[r["id"]] != r["text"] for r in everything)
    if stale:
        raise SystemExit(f"{stale} stored texts differ from normalize(source): run scripts/renormalize.py "
                         "and scripts/generate_local.py assemble first")
    changed = Counter()
    for r in everything:
        changed[f"{r['provenance']}/{r['condition']}/texts"] += 1
        changed[f"{r['provenance']}/{r['condition']}/changed"] += no_typo[r["id"]] != r["text"]
    texts = {"raw": {r["id"]: r["text_raw"] for r in everything}, "no_typography": no_typo}

    results = {}
    for variant in VARIANTS:
        if variant == "normalized":
            tr, cs, mono = train, dev_cs, dev_mono
        else:
            tr, cs, mono = (with_text(rs, texts[variant]) for rs in (train, dev_cs, dev_mono))
        results[variant] = {"format_features_alone": format_features_alone(cs),
                            "length_features_alone": {"cs": length_features_alone(cs),
                                                      "mono": length_features_alone(mono)}}
        for name in CONFIGS:
            featurizer, model, table = od.fit_config(name, tr, cs, {})
            mono_auroc = auroc(model.predict_proba(featurizer.transform(mono)).tolist(),
                               [r["provenance"] for r in mono])
            results[variant][name] = {"l2": table["l2"], "dev_auroc_cs": table["dev_auroc_cs"],
                                      "dev_auroc_mono": round(mono_auroc, 4)}
            print(f"  {variant:<14} {name:<20} dev AUROC cs {table['dev_auroc_cs']:.3f}  mono {mono_auroc:.3f}",
                  flush=True)
    share = {k.rsplit("/", 1)[0]: round(changed[k] / changed[k.rsplit("/", 1)[0] + "/texts"], 4)
             for k in changed if k.endswith("/changed")}
    out = {"generators": sorted({r["meta"]["model"] for r in everything if r["provenance"] == "ai"}),
           "n": {"train": len(train), "dev_cs": len(dev_cs), "dev_mono": len(dev_mono)},
           "share_changed_by_typography": dict(sorted(share.items())), "dev": results}
    od.TABLES.mkdir(parents=True, exist_ok=True)
    name = "shortcut_probes" + ("_" + "_".join(args.generators) if args.generators else "") + ".json"
    (od.TABLES / name).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["share_changed_by_typography"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
