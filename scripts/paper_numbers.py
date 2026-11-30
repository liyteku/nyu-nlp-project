"""Write paper/numbers.tex: every number in the paper, read from the result files.

    python scripts/paper_numbers.py

A number whose result file does not exist yet is written as a bold "??".
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "paper" / "numbers.tex"


def load(path: str):
    p = REPO_ROOT / path
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fmt_int(n) -> str:
    return f"{n:,}" if isinstance(n, int) else r"\textbf{??}"


def fmt_float(x, digits=2) -> str:
    return f"{x:.{digits}f}" if isinstance(x, (int, float)) else r"\textbf{??}"


def main() -> int:
    split = "test" if (REPO_ROOT / "results" / "tables" / "test_block_a.json").exists() else "dev"
    build = load("data/processed/build_summary.json") or {}
    lm = load("results/tables/lm_perplexity.json") or {}
    rounds = {n: load(f"data/annotation/screening/round{n}/agreement.json") or {} for n in (1, 2, 3, 4)}
    sources = load("results/tables/source_stats.json") or {}
    gen = load("results/tables/generation_rates.json") or {}
    first_probe = (load("results/tables/shortcut_probes_qwen3.5-4b.json") or {}).get("dev", {})
    pilot = (load("results/tables/generation_pilot_stats.json") or {}).get("v1", {})
    pilot_macros = {}
    for model, short in (("qwen3.5-4b", "Qwen"), ("gemma-4-e4b", "Gemma"), ("hunyuan-4b", "Hunyuan"),
                         ("internlm3-8b", "Intern")):
        p = pilot.get(model, {})
        pilot_macros[f"PilotCs{short}"] = fmt_int(p.get("accepted_cs"))
        pilot_macros[f"PilotMono{short}"] = fmt_int(p.get("accepted_mono"))
        pilot_macros[f"PilotLen{short}"] = fmt_float(p.get("mean_length_ratio"))
    any_pilot = next(iter(pilot.values()), {})
    pilot_macros["PilotGroupsCs"] = fmt_int(any_pilot.get("groups_cs"))
    pilot_macros["PilotGroupsMono"] = fmt_int(any_pilot.get("groups_mono"))

    def probe(variant, config, key="dev_auroc_cs"):
        return fmt_float(first_probe.get(variant, {}).get(config, {}).get(key))

    lengths = build.get("block_a_length_mean", {})
    block_a = build.get("block_a", {})
    n_cs = sum(v for k, v in block_a.items() if k.endswith("/cs")) if block_a else None
    macros = {
        "NWeiboPosts": fmt_int(sources.get("weibo_senti_100k", {}).get("posts")),
        "NRedditPosts": fmt_int(sources.get("reddit_china_irl", {}).get("posts")),
        "NBlockAcs": fmt_int(n_cs),
        "NBlockBgroups": fmt_int(sum(build["block_b_groups"].values()) if build.get("block_b_groups") else None),
        "LenWeiboCs": fmt_float(lengths.get("weibo_senti_100k/cs"), 1),
        "LenWeiboMono": fmt_float(lengths.get("weibo_senti_100k/mono"), 1),
        "LenRedditCs": fmt_float(lengths.get("reddit_china_irl/cs"), 1),
        "LenRedditMono": fmt_float(lengths.get("reddit_china_irl/mono"), 1),
        "NPoolTexts": fmt_int(lm.get("pool_texts")),
        "NPoolTokens": fmt_int(lm.get("pool_tokens")),
        "PplKN": fmt_float((lm.get("best_kn") or {}).get("dev_perplexity"), 1),
        "PplAddK": fmt_int(round((lm.get("best_add_k") or {}).get("dev_perplexity"))) if lm.get("best_add_k") else r"\textbf{??}",
        "KappaRoundOne": fmt_float(rounds[1].get("kappa_yes_no")),
        "KappaRoundTwo": fmt_float(rounds[2].get("kappa_yes_no")),
        "KappaRoundThree": fmt_float(rounds[3].get("kappa_yes_no")),
        "KappaFinal": fmt_float(rounds[4].get("kappa_yes_no")),
        "PrecisionFinal": (f"{100 * rounds[4]['block_a_precision']:.0f}\\%" if rounds[4].get("block_a_precision") is not None
                           else r"\textbf{??}"),
        # The first probe run (Qwen3.5-4B texts only), by version of the text.
        "ProbeFormatRaw": probe("raw", "probe_format"),
        "ProbeFormatFirstRun": probe("no_typography", "probe_format"),
        "ProbeFormatFirstRunMono": probe("no_typography", "probe_format", "dev_auroc_mono"),
        "ProbeFormatAfterStep": probe("normalized", "probe_format"),
        "ProbeFormatAfterStepMono": probe("normalized", "probe_format", "dev_auroc_mono"),
        "GOneRaw": probe("raw", "G1"),
        **pilot_macros,
        "GeneratorList": gen.get("generator_list_tex", r"(\textbf{??})"),
        "GenerationRates": gen.get("rates_tex", ""),
        "AbstractText": r"\textbf{(abstract to be written from the final results)}",
        "ResultsText": r"\textbf{(results to be written from results/tables/)}",
        "SplitName": split,
        "MedianTextChars": fmt_int(median_text_chars()),
        **run_two_probe_macros(),
        "ScreenFinalN": fmt_int(rounds[4].get("n")),
        "ScreenPrecisionN": fmt_int(rounds[4].get("block_a_n")),
        **held_out_macros(),
        **result_macros(split),
        **attack_macros(),
        **humanize_macros(),
        **lab_macros(),
    }
    lines = ["% Written by scripts/paper_numbers.py. Do not edit by hand."]
    for name, value in macros.items():
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    write_tables(split)
    write_attack_tables(REPO_ROOT / "paper" / "tables")
    write_lab_table(REPO_ROOT / "paper" / "tables")
    return 0


def run_two_probe_macros() -> dict:
    """The format probe on this run's dev posts (results/tables/shortcut_probes.json): raw text,
    normalized without the typography step, and normalized."""
    probes = (load("results/tables/shortcut_probes.json") or {}).get("dev", {})
    out = {}
    for variant, vstem in (("raw", "Raw"), ("no_typography", "NoTypo"), ("normalized", "Norm")):
        e = (probes.get(variant) or {}).get("probe_format") or {}
        out[f"ProbeTwoFormat{vstem}"] = fmt_float(e.get("dev_auroc_cs"))
    return out


def held_out_macros() -> dict:
    """The held-out generator's test texts: how many, and how many are the very texts of run 1's
    test split (data/archive/run1_local/), which run 1's final run scored."""
    def gemma(path):
        if not path.exists():
            return {}
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        return {r["id"]: r["text"] for r in rows if (r.get("meta") or {}).get("model") == "gemma-4-e4b"}
    now = gemma(REPO_ROOT / "data" / "processed" / "ai_block_a_test.jsonl")
    before = gemma(REPO_ROOT / "data" / "archive" / "run1_local" / "processed" / "ai_block_a_test.jsonl")
    return {"NHeldOutTexts": fmt_int(len(now) or None),
            "NHeldOutRunOne": fmt_int(sum(before.get(i) == t for i, t in now.items()) if before else None)}


def median_text_chars() -> int | None:
    """Median length in characters of every Block A text (human and AI, all splits) and every Q4
    comment: what a detector of this setting must take as input."""
    lengths = []
    paths = [*(REPO_ROOT / "data" / "processed").glob("*block_a_*.jsonl"),
             REPO_ROOT / "data" / "processed" / "attack" / "ai_attack_main.jsonl"]
    for path in paths:
        if path.exists():
            with open(path, encoding="utf-8") as f:
                lengths += [len(json.loads(line)["text"]) for line in f if line.strip()]
    return sorted(lengths)[len(lengths) // 2] if lengths else None


ZERO_SHOT = ("log_likelihood", "log_rank", "entropy", "lrr", "fast_detectgpt", "binoculars")
FAMILIES = {"ernie45": "Ernie", "qwen25": "Qwen"}
MACRO_STEMS = {  # detector -> letters-only stem of its macros in the text
    "aigc_short_zh": "Aigc", "hc3_roberta_zh": "Hc", "desklib_en": "Desklib",
    "maxent_G1": "OursGOne", "maxent_G1_G2_G3": "Ours", "maxent_G3": "OursGThree",
    "maxent_G1_G2_G3-nopunct": "OursNoPunct", "perplexity_trigram": "Trigram",
    "lab_ensemble_balanced_reviews": "Lab",
    **{f"{z}_{f}": stem + fam
       for z, stem in (("fast_detectgpt", "Fdg"), ("binoculars", "Bino"), ("log_likelihood", "Ll"),
                       ("log_rank", "Lr"), ("entropy", "Ent"), ("lrr", "Lrr"))
       for f, fam in FAMILIES.items()},
}
MISSING = r"\textbf{??}"


def percent(x) -> str:
    """A share as a whole percentage for the text, e.g. 0.136 -> 14\\%."""
    return f"{100 * x:.0f}\\%" if isinstance(x, (int, float)) else MISSING


def _signed_macro(x) -> str:
    return signed(x) if isinstance(x, (int, float)) else MISSING


def result_macros(split: str) -> dict:
    """Numbers quoted in the results section, from the result files of ``split``."""
    a = load(f"results/tables/{split}_block_a.json") or {}
    b = load(f"results/tables/{split}_block_b.json") or {}
    ours = load("results/tables/our_detector_dev.json") or {}
    rates = (load("results/tables/generation_rates.json") or {}).get("table", {})
    m = {}
    for det, stem in MACRO_STEMS.items():
        r = a.get(det) or {}
        cs, mono = r.get("cs") or {}, r.get("mono") or {}
        diff, tr = r.get("cs_minus_mono") or {}, r.get("transfer_mono_threshold_to_cs") or {}
        m[f"{stem}Cs"] = fmt_float(cs.get("auroc"))
        m[f"{stem}Mono"] = fmt_float(mono.get("auroc"))
        m[f"{stem}Delta"] = _signed_macro((diff.get("all") or {}).get("difference"))
        m[f"{stem}DeltaLM"] = _signed_macro((diff.get("all/length_matched") or {}).get("difference"))
        m[f"{stem}DeltaCi"] = ci_macro(diff.get("all"), signed_values=True)
        for model, short in GEN_SHORT.items():
            m[f"{stem}Delta{short}Gen"] = _signed_macro((diff.get(model) or {}).get("difference"))
            m[f"{stem}Delta{short}GenLM"] = _signed_macro((diff.get(f"{model}/length_matched") or {}).get("difference"))
        m[f"{stem}CsCi"], m[f"{stem}MonoCi"] = ci_macro(cs), ci_macro(mono)
        m[f"{stem}CsCiPrecise"], m[f"{stem}MonoCiPrecise"] = ci_macro(cs, 3), ci_macro(mono, 3)
        m[f"{stem}CsPrecise"], m[f"{stem}MonoPrecise"] = fmt_float(cs.get("auroc"), 3), fmt_float(mono.get("auroc"), 3)
        m[f"{stem}OwnRecallCs"] = fmt_float((cs.get("at_own_threshold") or {}).get("recall"))
        m[f"{stem}OwnRecallMono"] = fmt_float((mono.get("at_own_threshold") or {}).get("recall"))
        m[f"{stem}TransferRecall"] = fmt_float(tr.get("recall"))
        m[f"{stem}TransferRecallPct"] = percent(tr.get("recall"))
        m[f"{stem}TransferFpr"] = fmt_float(tr.get("fpr"))
        m[f"{stem}TransferFprPct"] = percent(tr.get("fpr"))
        m[f"{stem}LengthMatchedCs"] = fmt_float((cs.get("length_matched") or {}).get("auroc"))
        m[f"{stem}LengthMatchedMono"] = fmt_float((mono.get("length_matched") or {}).get("auroc"))
        m[f"{stem}HeldOut"] = fmt_float((r.get("held_out_generator") or {}).get("auroc"))
        for cond, c in (("cs", "Cs"), ("mono", "Mono")):
            by_gen = (r.get(cond) or {}).get("by_generator") or {}
            for model, short in GEN_SHORT.items():
                m[f"{stem}{c}{short}Gen"] = fmt_float((by_gen.get(model) or {}).get("auroc"))
            bands = list(((r.get(cond) or {}).get("by_length") or {}).values())
            for i, word in enumerate(("One", "Two", "Three")):
                m[f"{stem}{c}Band{word}"] = fmt_float((bands[i] or {}).get("auroc")) if i < len(bands) else MISSING
        rb = b.get(det) or {}
        for key, label in (("BHuman", "human_original_vs_translation"), ("BAi", "ai_topic_vs_mono_rewrite"),
                           ("BControl", "human_translation_vs_control"), ("BOrigControl", "human_original_vs_control")):
            m[f"{stem}{key}"] = _signed_macro(((rb.get(label) or {}).get("scores") or {}).get("median_difference"))
            decisions = (rb.get(label) or {}).get("decisions") or {}
            for cond, c in (("rate_mono", "Mono"), ("rate_cs", "Cs")):
                value = decisions.get(cond)
                m[f"{stem}{key}Flag{c}"] = (f"{100 * value:.0f}\\%" if isinstance(value, (int, float)) else MISSING)

    zero_shot = [d for d in a if d.startswith(ZERO_SHOT)]

    def extreme(values):
        values = [v for v in values if isinstance(v, (int, float))]
        return (min(values), max(values)) if values else (None, None)
    lo, hi = extreme([(a[d].get("cs") or {}).get("auroc") for d in zero_shot])
    m["ZeroShotMinCs"], m["ZeroShotMaxCs"] = fmt_float(lo), fmt_float(hi)
    lo, hi = extreme([(a[d].get("mono") or {}).get("auroc") for d in zero_shot])
    m["ZeroShotMinMono"], m["ZeroShotMaxMono"] = fmt_float(lo), fmt_float(hi)
    transfer = extreme([(a[d].get("transfer_mono_threshold_to_cs") or {}).get("recall") for d in zero_shot])[1]
    own = extreme([((a[d].get("cs") or {}).get("at_own_threshold") or {}).get("recall") for d in zero_shot])[1]
    m["ZeroShotMaxTransferRecall"], m["ZeroShotMaxTransferRecallPct"] = fmt_float(transfer), percent(transfer)
    m["ZeroShotMaxOwnRecallCs"], m["ZeroShotMaxOwnRecallCsPct"] = fmt_float(own), percent(own)
    # Q2: zero-shot scores lower for the code-switched version, significantly, in both kinds of pairs.
    lower_both = 0
    for d in zero_shot:
        pairs = [(b.get(d) or {}).get(k) for k in ("human_original_vs_translation", "ai_topic_vs_mono_rewrite")]
        if all(p and p["scores"]["median_difference"] < 0 and p["scores"].get("p_holm", 1) < 0.05 for p in pairs):
            lower_both += 1
    m["ZeroShotLowerBoth"], m["ZeroShotCount"] = str(lower_both), str(len(zero_shot))
    some = next(iter(b.values()), {})
    m["NHumanPairs"] = fmt_int(((some.get("human_original_vs_translation") or {}).get("scores") or {}).get("n"))
    m["NAiPairs"] = fmt_int(((some.get("ai_topic_vs_mono_rewrite") or {}).get("scores") or {}).get("n"))

    shares = load(f"results/tables/{split}_length_match.json") or {}
    for model, short in GEN_SHORT.items():
        for cond, c in (("cs", "Cs"), ("mono", "Mono")):
            e = shares.get(f"{model}/{cond}") or {}
            m[f"LengthMatched{short}{c}"] = pct(e.get("share_matched")).replace(".0\\%", "\\%") if e else MISSING
            m[f"LengthRatio{short}{c}"] = fmt_float(e.get("mean_length_ratio"))

    cross_gen = ours.get("cross_generator_G1+G2+G3") or {}
    for key, name in (("qwen3.5-4b->qwen3.5-4b", "CrossQwenQwen"), ("qwen3.5-4b->internlm3-8b", "CrossQwenIntern"),
                      ("internlm3-8b->internlm3-8b", "CrossInternIntern"), ("internlm3-8b->qwen3.5-4b", "CrossInternQwen")):
        m[name] = fmt_float(cross_gen.get(key))
    unseen = ours.get("unseen_generators_run1_dev") or {}  # run 2: run 1's generators, never trained on
    for model, short in GEN_SHORT.items():
        for config, cstem in (("G1", "GOne"), ("G1+G2+G3", "")):
            m[f"OursUnseen{cstem}{short}"] = fmt_float(unseen.get(f"{config}->{model}"))
    cross_source = ours.get("cross_source_G1+G2+G3") or {}
    m["CrossWeiboReddit"] = fmt_float(cross_source.get("weibo_senti_100k->reddit_china_irl"))
    m["CrossRedditWeibo"] = fmt_float(cross_source.get("reddit_china_irl->weibo_senti_100k"))
    for config, name in (("probe_length", "ProbeLength"), ("probe_format", "ProbeFormat"),
                         ("probe_english_share", "ProbeEnglish")):
        m[f"{name}Cs"] = fmt_float((ours.get(config) or {}).get("dev_auroc_cs"))
        m[f"{name}Mono"] = fmt_float((ours.get(config) or {}).get("dev_auroc_mono"))

    for model, short in GEN_SHORT.items():
        for block in ("A", "B"):
            e = rates.get(f"write/{block}/{model}") or {}
            m[f"Collapse{short}{block}"] = pct(e.get("collapse_rate")) if e else MISSING
            m[f"Accepted{short}{block}"] = fmt_int(e.get("accepted_groups"))
            m[f"Groups{short}{block}"] = fmt_int(e.get("groups"))
    for block in ("a", "b"):
        n = 0
        for s in ("train", "dev", "test"):
            path = REPO_ROOT / "data" / "processed" / f"ai_block_{block}_{s}.jsonl"
            if path.exists():
                n += sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        m[f"NAiRecords{block.upper()}"] = fmt_int(n) if n else MISSING
    return m


# --------------------------------------------------------------------------- Q4 (scripts/attack.py)

GEN_SHORT = {"deepseek-flash": "Deep", "qwen3.5-4b": "Qwen", "internlm3-8b": "Intern", "gemma-4-e4b": "Gemma"}
CONTRAST_STEMS = {"cs_vs_plain": "CsPlain", "swap_vs_syn": "SwapSyn", "swap_vs_plain": "SwapPlain"}


def pct1(x) -> str:
    """A share as a percentage with one decimal, e.g. 0.6573 -> 65.7\\%."""
    return f"{100 * x:.1f}\\%" if isinstance(x, (int, float)) else MISSING


def pval(p) -> str:
    """A p value for the text: 3 decimals, or m x 10^e below 0.001."""
    if not isinstance(p, (int, float)):
        return MISSING
    if p < 0.001:
        mantissa, exponent = f"{p:.1e}".split("e")
        return rf"${mantissa}\times10^{{{int(exponent)}}}$"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def attack_macros() -> dict:
    """Numbers of Q4 (the attack experiment) and its two defenses, from results/tables/attack*.json."""
    a = load("results/tables/attack.json") or {}
    d = load("results/tables/attack_defense.json") or {}
    back = load("results/tables/attack_back.json") or {}
    runs = (load("results/tables/attack_generation.json") or {}).get("runs", {})
    contexts = load("data/processed/attack/contexts_summary.json") or {}
    detectors = a.get("detectors") or {}
    some = (detectors.get("aigc_short_zh") or {}).get("contrasts", {}).get("cs_vs_plain", {}).get("decisions_mono", {})
    m = {"QContexts": fmt_int(contexts.get("main")), "QPilotContexts": fmt_int(contexts.get("pilot")),
         "QComments": fmt_int(sum(v["n"] for v in (a.get("descriptive") or {}).values()) or None),
         "QPairs": fmt_int(int(some["n"]) if "n" in some else None)}
    for g, gs in GEN_SHORT.items():
        run = (runs.get(g) or {}).get(f"cs/{g}") or {}
        m[f"QAccepted{gs}"] = fmt_int(run.get("accepted"))
        m[f"QFirst{gs}"] = percent(run.get("first_try_accept_rate"))
    for det, stem in MACRO_STEMS.items():
        e = detectors.get(det) or {}
        for label, cstem in CONTRAST_STEMS.items():
            k = (e.get("contrasts") or {}).get(label) or {}
            dm = k.get("decisions_mono") or {}
            m[f"Q{stem}{cstem}A"], m[f"Q{stem}{cstem}B"] = pct1(dm.get("rate_cs")), pct1(dm.get("rate_mono"))
            m[f"Q{stem}{cstem}ARound"], m[f"Q{stem}{cstem}BRound"] = percent(dm.get("rate_cs")), percent(dm.get("rate_mono"))
            m[f"Q{stem}{cstem}P"] = pval(dm.get("p_holm"))
            if label == "cs_vs_plain":
                for g, gs in GEN_SHORT.items():
                    gd = ((k.get("by_generator") or {}).get(g) or {}).get("decisions_mono") or {}
                    m[f"Q{stem}{cstem}{gs}A"], m[f"Q{stem}{cstem}{gs}B"] = percent(gd.get("rate_cs")), percent(gd.get("rate_mono"))
        c = e.get("conditions") or {}
        for cond in ("plain", "cs", "syn", "swap"):
            m[f"Q{stem}Rate{cond.capitalize()}"] = pct1((c.get(cond) or {}).get("flag_rate_mono"))
        m[f"Q{stem}CsThrPlain"] = percent((c.get("plain") or {}).get("flag_rate_cs"))
        m[f"Q{stem}CsThrCs"] = percent((c.get("cs") or {}).get("flag_rate_cs"))
        m[f"Q{stem}AucPlain"] = fmt_float((c.get("plain") or {}).get("auroc_vs_dev_humans"))
        m[f"Q{stem}AucCs"] = fmt_float((c.get("cs") or {}).get("auroc_vs_dev_humans"))
        de = (d.get("detectors") or {}).get(det) or {}
        for variant, vstem in (("all", "All"), ("non_latin", "Mask")):
            v = de.get(variant) or {}
            pairs = ((v.get("contrasts") or {}).get("cs_vs_plain") or {}).get("decisions_mono") or {}
            m[f"Q{vstem}{stem}Cs"], m[f"Q{vstem}{stem}Plain"] = pct1(pairs.get("rate_cs")), pct1(pairs.get("rate_mono"))
            m[f"Q{vstem}{stem}Fpr"] = pct1(v.get("fpr_dev_human_cs"))
        be = (back.get("detectors") or {}).get(det) or {}
        h = (be.get("human_cs_back_vs_original") or {}).get("decisions_mono") or {}
        o = (be.get("cs_back_vs_original") or {}).get("decisions_mono") or {}
        p = (be.get("cs_back_vs_plain") or {}).get("decisions_mono") or {}
        # The same pairs as the defense table: translated code-switched comment against the plain one.
        m[f"QBack{stem}Cs"], m[f"QBack{stem}Plain"] = pct1(p.get("rate_cs")), pct1(p.get("rate_mono"))
        m[f"QBack{stem}CsOrig"] = pct1(o.get("rate_mono"))
        m[f"QBack{stem}Fpr"], m[f"QBack{stem}FprOrig"] = pct1(h.get("rate_cs")), pct1(h.get("rate_mono"))
    for key, fam in FAMILIES.items():
        mech = (d.get("mechanism") or {}).get(key) or {}
        for group, gstem in (("ai_cs", ""), ("human_cs", "Human")):
            g = mech.get(group) or {}
            m[f"QSurpLatin{gstem}{fam}"] = fmt_float(g.get("mean_surprisal_latin"), 1)
            m[f"QSurpOther{gstem}{fam}"] = fmt_float(g.get("mean_surprisal_other"), 1)
    translated = back.get("translated") or {}
    m["QBackHumanN"] = fmt_int((translated.get("human_cs") or [None])[0])
    m["QBackHumanAsked"] = fmt_int((translated.get("human_cs") or [None, None])[1])
    return m


def humanize_macros() -> dict:
    """The second attack (scripts/humanize_attack.py): every Q4 detector on the plain comments and
    on their "real person" rewrites by DeepSeek (Hum...Ds) and by Gemma (Hum...Gemma), both folds."""
    m = {}
    for key, rstem in (("attack_humanize", "Ds"), ("attack_humanize_gemma", "Gemma")):
        h = load(f"results/tables/{key}.json") or {}
        m[f"QHumN{rstem}"] = fmt_int(sum(v[0] for v in (h.get("rewritten") or {}).values()) or None)
        for det, stem in MACRO_STEMS.items():
            e = ((h.get("detectors") or {}).get(det) or {}).get("humanized_vs_plain") or {}
            dm = e.get("decisions_mono") or {}
            m[f"QHum{stem}Plain{rstem}"] = percent(dm.get("rate_mono"))
            m[f"QHum{stem}{rstem}"] = percent(dm.get("rate_cs"))
            m[f"QHum{stem}{rstem}P"] = pval(dm.get("p_holm"))
    style = load("results/tables/attack_humanize_style.json") or {}
    for key, sstem in (("plain", "Plain"), ("human_replies", "Human"), ("deepseek-flash", "Ds"), ("gemma-4-e4b", "Gemma")):
        m[f"QStyle{sstem}"] = percent((style.get(key) or {}).get("share_with_particle"))
    return m


LAB_ROWS = (  # the lab table: (result file, label); None is a rule
    ("aigc_offtheshelf", "Released AIGC short, not fine-tuned"),
    ("bert_aigc_cs_mono", "Fine-tuned on Block A train (3 seeds)"),
    ("bert_aigc_all_balanced", "+ extra pool, augm., comments, run 1, human cs"),
    ("bert_aigc_all_balanced_rednote", "+ RedNote (matched human)"),
    ("bert_aigc_all_balanced_rednote_all", "+ RedNote (all human)"),
    ("bert_aigc_all_balanced_rednote_freeze6", "+ RedNote, lower 6 layers frozen"),
    ("bert_aigc_all_balanced_rednote_reviews", "+ RedNote and reviews"),
    None,
    ("ensemble_balanced_reviews", "Frozen: ensemble of 3 and 7"),
)


def _lab_row(r: dict) -> list:
    q = (r.get("q4_fold0") or r.get("q4_fold1") or {}).get("all", {})
    gemma = (r.get("humanize_gemma") or {}).get("all", {})

    def f(x):
        return f"{x:.3f}" if isinstance(x, (int, float)) else "--"

    def p(x):
        return f"{100 * x:.1f}" if isinstance(x, (int, float)) else "--"
    return [f(r.get("auroc_cs")), f(r.get("auroc_mono")), p(r.get("fpr_cs_at_mono")), p(r.get("comments_fpr")),
            p(r.get("rednote_fpr")), p(r.get("dmsc_fpr_cs")), f(r.get("rednote_auroc_held_out_families")),
            p(min(q[c] for c in ("plain", "cs", "syn", "swap")) if q else None), p(gemma.get("humanized"))]


def write_lab_table(out_dir: Path) -> None:
    """paper/tables/lab.tex: the detector lab's main variants on the dev battery, and the frozen
    detector once more on the test halves (results/tables/lab/, results/tables/test_lab.json)."""
    rows, number = [], 0
    for entry in LAB_ROWS:
        if entry is None:
            rows.append(r"\midrule")
            continue
        r = _lab_result(entry[0])
        if r:
            number += 1
            rows.append(f"{number}. {entry[1]} & " + " & ".join(_lab_row(r)) + r" \\")
    test = load("results/tables/test_lab.json")
    if test:
        rows.append(r"\midrule")
        rows.append(r"\textit{Frozen, test halves} & " + " & ".join(_lab_row(test)) + r" \\")
    if not rows:
        return
    (out_dir / "lab.tex").write_text("\n".join([
        r"\begin{tabular}{@{}lccccccccc@{}}", r"\toprule",
        r" & \multicolumn{2}{c}{Block A AUROC} & \multicolumn{4}{c}{Human texts flagged (\%)} & Unseen & "
        r"\multicolumn{2}{c}{AI comments flagged (\%)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-7}\cmidrule(lr){9-10}",
        r"Variant & cs & mono & cs posts & comm. & RedNote & Douban cs & families & Q4 min & rewrites \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")


def lab_macros() -> dict:
    """Numbers of the detector lab (results/tables/lab/*.json, dev) and of its frozen detector on
    the test halves (results/tables/test_lab.json)."""
    m = {}
    variants = {"Released": "aigc_offtheshelf", "Weibo": "bert_aigc_all_balanced", "Base": "bert_aigc_cs_mono",
                "Rednote": "bert_aigc_all_balanced_rednote", "RednoteAll": "bert_aigc_all_balanced_rednote_all",
                "Freeze": "bert_aigc_all_balanced_rednote_freeze6", "Reviews": "bert_aigc_all_balanced_rednote_reviews",
                "Frozen": "ensemble_balanced_reviews", "Pair": "ensemble_balanced_pair",
                "WithReleased": "ensemble_offtheshelf_all_balanced_rednote", "Aug": "bert_aigc_augment",
                "Comments": "bert_aigc_extra_augment_comments", "All": "bert_aigc_all",
                "Hc": "bert_hc3_cs_mono", "Maxent": "maxent_cs"}
    for vstem, name in variants.items():
        m.update(_lab_entry_macros(f"Lab{vstem}", _lab_result(name), fold="q4_fold0"))
    m.update(_lab_entry_macros("LabTest", load("results/tables/test_lab.json") or {}, fold="q4_fold1"))
    names = {p.stem.split("_s")[0] if p.stem[-3:-1] == "_s" else p.stem
             for p in (REPO_ROOT / "results" / "tables" / "lab").glob("*.json")}
    m["NLabVariants"] = fmt_int(len(names) or None)
    m["NLabFineTuned"] = fmt_int(sum(n.startswith("bert_") for n in names) or None)
    m["NLabEnsembles"] = fmt_int(sum(n.startswith("ensemble_") for n in names) or None)
    m["NLabMaxent"] = fmt_int(sum(n.startswith("maxent_") for n in names) or None)
    return m


def _lab_result(name: str) -> dict:
    """A lab variant's results: the mean over its seeds (<name>_s<k>.json) when it was run with
    several, else its one result file."""
    seeds = sorted((REPO_ROOT / "results" / "tables" / "lab").glob(f"{name}_s[0-9].json"))
    if len(seeds) < 2:
        return load(f"results/tables/lab/{name}.json") or {}
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in seeds]

    def mean(values):
        if all(isinstance(v, dict) for v in values):
            return {k: mean([v.get(k) for v in values]) for k in values[0]}
        nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
        return sum(nums) / len(nums) if len(nums) == len(values) else values[0]
    return {k: mean([r.get(k) for r in runs]) for k in runs[0]}


def _lab_entry_macros(stem: str, r: dict, fold: str) -> dict:
    def f3(x):
        return fmt_float(x, 3) if isinstance(x, (int, float)) else MISSING
    q = (r.get(fold) or {}).get("all", {})
    out = {f"{stem}AucCs": f3(r.get("auroc_cs")), f"{stem}AucMono": f3(r.get("auroc_mono")),
           f"{stem}FprCs": pct1(r.get("fpr_cs_at_mono")), f"{stem}FprMono": pct1(r.get("fpr_mono_at_mono")),
           f"{stem}RecallCs": pct1(r.get("recall_cs_at_mono")), f"{stem}RecallMono": pct1(r.get("recall_mono_at_mono")),
           f"{stem}Ascend": pct1(r.get("ascend_fpr")), f"{stem}CommentsFpr": pct1(r.get("comments_fpr")),
           f"{stem}CommentsPlain": f3(r.get("comments_auroc_plain")), f"{stem}CommentsCs": f3(r.get("comments_auroc_cs")),
           f"{stem}GemmaPlain": f3(r.get("gemma_comments_auroc_plain")), f"{stem}GemmaCs": f3(r.get("gemma_comments_auroc_cs")),
           f"{stem}Rednote": f3(r.get("rednote_auroc")), f"{stem}RednoteSeen": f3(r.get("rednote_auroc_seen_families")),
           f"{stem}RednoteHeld": f3(r.get("rednote_auroc_held_out_families")),
           f"{stem}RednoteFpr": pct1(r.get("rednote_fpr")), f"{stem}RednoteRecall": percent(r.get("rednote_recall")),
           f"{stem}RednoteOwn": percent(r.get("rednote_recall_own_threshold")),
           f"{stem}DmscCs": pct1(r.get("dmsc_fpr_cs")), f"{stem}DmscMono": pct1(r.get("dmsc_fpr_mono")),
           f"{stem}BlockB": f3(r.get("block_b_auroc"))}
    for c, cstem in (("plain", "Plain"), ("cs", "Cs"), ("syn", "Syn"), ("swap", "Swap")):
        out[f"{stem}Q{cstem}"] = percent(q.get(c))
    for key, rstem in (("humanize", "Ds"), ("humanize_gemma", "Gemma")):
        h = (r.get(key) or {}).get("all", {})
        out[f"{stem}Hum{rstem}"], out[f"{stem}HumPlain{rstem}"] = percent(h.get("humanized")), percent(h.get("plain"))
    by = r.get("rednote_by_model") or {}
    for fam, fstem in (("claude", "Claude"), ("gemini", "Gemini"), ("deepseek", "Deepseek"), ("gpt", "Gpt"),
                       ("qwen", "Qwen"), ("glm", "Glm")):
        vals = [v["auroc"] for k, v in by.items() if k.startswith(fam) and isinstance(v.get("auroc"), (int, float))]
        out[f"{stem}Rednote{fstem}"] = f3(sum(vals) / len(vals)) if vals else MISSING
    unseen = r.get("unseen") or {}
    for model, gstem in (("gemma-4-e4b", "Gemma"), ("internlm3-8b", "Intern"), ("qwen3.5-4b", "Qwen")):
        out[f"{stem}Unseen{gstem}"] = f3(unseen.get(model))
    return out


Q4_ROWS = (  # top to bottom, in the Q4 table and figure
    "aigc_short_zh", "hc3_roberta_zh", "desklib_en",
    *(f"{z}_{f}" for f in ("ernie45", "qwen25")
      for z in ("fast_detectgpt", "binoculars", "log_likelihood", "log_rank", "lrr", "entropy")),
    "maxent_G1", "maxent_G1_G2_G3",
)


def _rate(x) -> str:
    return f"{100 * x:.1f}" if isinstance(x, (int, float)) else "--"


def _p_cell(p) -> str:
    if not isinstance(p, (int, float)):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def write_attack_tables(out_dir: Path) -> None:
    """paper/tables/q4.tex (attack and defenses) and paper/figures/q4_flags.tex from the Q4 tables."""
    a = load("results/tables/attack.json")
    if not a:
        return
    detectors = a["detectors"]
    d = (load("results/tables/attack_defense.json") or {}).get("detectors", {})
    back = (load("results/tables/attack_back.json") or {}).get("detectors", {})
    rows, points = [], []
    names = [n for n in Q4_ROWS if n in detectors]
    for i, name in enumerate(names):
        k = detectors[name]["contrasts"]
        cp, ss = k["cs_vs_plain"]["decisions_mono"], k["swap_vs_syn"]["decisions_mono"]
        mask = (d.get(name) or {}).get("non_latin") or {}
        mask_cs = ((mask.get("contrasts") or {}).get("cs_vs_plain") or {}).get("decisions_mono") or {}
        b = back.get(name) or {}
        b_cs = (b.get("cs_back_vs_plain") or {}).get("decisions_mono") or {}
        b_h = (b.get("human_cs_back_vs_original") or {}).get("decisions_mono") or {}
        rows.append(f"{pretty(name)} & {_rate(cp['rate_mono'])} & {_rate(cp['rate_cs'])} & {_p_cell(cp.get('p_holm'))} & "
                    f"{_rate(ss['rate_mono'])} & {_rate(ss['rate_cs'])} & {_p_cell(ss.get('p_holm'))} & "
                    f"{_rate(mask_cs.get('rate_cs'))} & {_rate(b_cs.get('rate_cs'))} & "
                    f"{_rate(b_h.get('rate_mono'))} & {_rate(mask.get('fpr_dev_human_cs'))} & {_rate(b_h.get('rate_cs'))} \\\\")
        if name in ("maxent_G1",):
            rows[-1] = r"\midrule" + "\n" + rows[-1]
        points.append((100 * cp["rate_mono"], 100 * cp["rate_cs"], len(names) - i))
    (out_dir / "q4.tex").write_text("\n".join([
        r"\begin{tabular}{@{}lccccccccccc@{}}", r"\toprule",
        r" & \multicolumn{3}{c}{Prompt attack} & \multicolumn{3}{c}{Edit} & \multicolumn{2}{c}{Defenses, cs} & "
        r"\multicolumn{3}{c}{Human cs posts} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}\cmidrule(lr){10-12}",
        r"Detector & plain & cs & $p_{\text{Holm}}$ & syn & swap & $p_{\text{Holm}}$ & zh only & back & as is & zh only & back \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")


DETECTOR_NAMES = {
    "log_likelihood": "Log-likelihood", "log_rank": "Log-rank", "entropy": "Entropy", "lrr": "LRR",
    "fast_detectgpt": "Fast-DetectGPT", "binoculars": "Binoculars",
    "hc3_roberta_zh": "HC3 RoBERTa (zh)", "aigc_short_zh": "AIGC short (zh)", "desklib_en": "Desklib (en)",
    "maxent_G1": "Ours: G1", "maxent_G1_G2": "Ours: G1+G2", "maxent_G1_G2_G3": "Ours: G1+G2+G3",
    "maxent_G3": "Ours: G3", "perplexity_trigram": "Trigram perplexity",
    "maxent_G1-nopunct": "Ours: G1, no punct.", "maxent_G1_G2_G3-nopunct": "Ours: G1+G2+G3, no punct.",
    "lab_ensemble_balanced_reviews": "Ours: fine-tuned",
}


def ci_macro(entry, digits: int = 2, signed_values: bool = False) -> str:
    """A 95% interval as "[0.81, 0.87]", from an entry with "ci"; differences with their sign."""
    if not entry or not entry.get("ci"):
        return MISSING
    if signed_values:
        return f"[{signed(entry['ci'][0], True)}, {signed(entry['ci'][1], True)}]"
    return f"[{entry['ci'][0]:.{digits}f}, {entry['ci'][1]:.{digits}f}]"


def ours_last(name: str):
    """Table order: ready-made detectors first, then ours (the fine-tuned one last)."""
    return (name.startswith(("maxent", "perplexity", "lab_")), name.startswith("lab_"), name)


ABLATION_ROWS = [
    ("majority", "Majority class"), ("perplexity", "Trigram perplexity"), None,
    ("G1", "G1"), ("G1+G2", "G1+G2"), ("G1+G2+G3", "G1+G2+G3"), ("G3", "G3"), None,
    ("G1-nopunct", "G1, no punctuation"), ("G1+G2+G3-nopunct", "G1+G2+G3, no punctuation"),
]


def pct(x) -> str:
    return f"{100 * x:.1f}\\%" if isinstance(x, (int, float)) else "--"


def pretty(name: str) -> str:
    for suffix, family in (("_qwen25", " (Qwen)"), ("_ernie45", " (ERNIE)")):
        if name.endswith(suffix):
            return DETECTOR_NAMES.get(name[: -len(suffix)], name) + family
    return DETECTOR_NAMES.get(name, name.replace("_", r"\_"))


def signed(x, keep_sign: bool = False) -> str:
    """Two decimals with a sign: a true minus sign that never breaks from its number. A value
    that rounds to zero is +0.00, unless keep_sign (the bound of an interval): then it keeps the
    sign of the unrounded value, so that an interval that excludes zero shows it ([-0.08, -0.00])."""
    if not isinstance(x, (int, float)):
        return "--"
    value = round(x, 2) + 0.0
    negative = value < 0 or (keep_sign and value == 0 and x < 0)
    sign = r"\textminus " if negative else "+"
    return r"\mbox{" + sign + f"{abs(value):.2f}" + "}"


def auroc_only(entry) -> str:
    return f"{entry['auroc']:.2f}" if entry and "auroc" in entry else "--"


def q2_cell(entry) -> str:
    """Q2's median difference (code-switched minus Chinese-only) in the Q1 table, marked "ns"
    when the Holm-corrected Wilcoxon test is not significant at 0.05."""
    if not entry or not entry.get("scores"):
        return "--"
    sc = entry["scores"]
    p = sc.get("p_holm", sc.get("p_value"))
    return signed(sc["median_difference"]) + (r"\textsuperscript{ns}" if p is None or p >= 0.05 else "")


def delta_cell(entry) -> str:
    if not entry or "difference" not in entry:
        return "--"
    return f"{signed(entry['difference'])} [{signed(entry['ci'][0], True)}, {signed(entry['ci'][1], True)}]"


def cell(entry) -> str:
    if not entry or "auroc" not in entry:
        return "--"
    return f"{entry['auroc']:.2f} [{entry['ci'][0]:.2f}, {entry['ci'][1]:.2f}]"


# Variants of our detector left out of the Q1/Q2 table, which keeps the full detector, G3 alone
# and the perplexity baseline; the paper gives their numbers in the text (macros), and the
# ablation table (written only if main.tex inputs it) shows them all.
ABLATION_ONLY = {"maxent_G1", "maxent_G1_G2", "maxent_G1-nopunct", "maxent_G1_G2_G3-nopunct"}
FIGURE_DETECTORS = (  # top to bottom: the main detectors (every detector is in Tables q1 and q4)
    "aigc_short_zh", "hc3_roberta_zh",
    *(f"{z}_{f}" for f in ("ernie45", "qwen25") for z in ("fast_detectgpt", "binoculars", "log_likelihood")),
    "maxent_G1_G2_G3", "lab_ensemble_balanced_reviews",
)
# Colors: slots 1 and 2 of the dataviz reference palette (light mode), checked with its
# validator (CVD Delta E 24.7, normal vision 33.6); the two versions also differ in marker shape.
FIGURE_COLORS = {"vizMono": "2A78D6", "vizCs": "EB6834", "vizLink": "B4B2AC", "vizGrid": "E6E5E1",
                 "vizAxis": "8A8984", "vizText": "0B0B0B", "vizMuted": "52514E"}


def write_flags_figure(b: dict, attack: dict | None, out_dir: Path) -> None:
    """paper/figures/flags.tex: share flagged as AI at the 5%-FPR threshold, without against with
    code-switching: Q2's human and AI pairs (Chinese-only version against code-switched version)
    and, if Q4 has run, its AI comments (plain prompt against the request to code-switch)."""
    names = [n for n in FIGURE_DETECTORS if n in b]
    if not names:
        return
    panels = []
    sources = [(b, "human_original_vs_translation", "decisions", r"Q2, human pairs\\(false positives)"),
               (b, "ai_topic_vs_mono_rewrite", "decisions", r"Q2, AI pairs\\(recall)")]
    if attack:
        sources.append(({n: e["contrasts"] for n, e in attack["detectors"].items()}, "cs_vs_plain", "decisions_mono",
                        r"Q4, AI comments\\(recall)"))
    for data, label, key, title in sources:
        points = []
        for i, name in enumerate(names):
            d = (((data.get(name) or {}).get(label) or {}).get(key)) or {}
            if "rate_mono" in d:
                points.append((100 * d["rate_mono"], 100 * d["rate_cs"], len(names) - i))
        top = max([max(m, c) for m, c, _ in points] + [1.0])
        xmax = 5 * (int(top / 5) + 1) if top < 40 else 10 * (int(top / 10) + 1)
        lines = [rf"\nextgroupplot[title={{{title}}}, xmin=0, xmax={xmax}]"]
        lines += [rf"\addplot[vizLink, line width=0.8pt, forget plot] coordinates {{({m:.1f},{y}) ({c:.1f},{y})}};"
                  for m, c, y in points]
        lines.append(r"\addplot[only marks, mark=o, mark size=1.8pt, draw=vizMono, line width=0.9pt] coordinates {"
                     + " ".join(f"({m:.1f},{y})" for m, _, y in points) + "};")
        lines.append(r"\addplot[only marks, mark=*, mark size=1.8pt, fill=vizCs, draw=white, line width=0.3pt] coordinates {"
                     + " ".join(f"({c:.1f},{y})" for _, c, y in points) + "};")
        panels.append(lines)
    labels = ",".join("{" + pretty(n).replace("_", r"\_") + "}" for n in reversed(names))
    out = ["% Written by scripts/paper_numbers.py. Do not edit by hand.",
           *(rf"\definecolor{{{k}}}{{HTML}}{{{v}}}" for k, v in FIGURE_COLORS.items()),
           r"\begin{tikzpicture}",
           r"\begin{groupplot}[",
           # No legend: the caption says what the hollow and filled marks are, and a legend box
           # inside a panel would hide some of its points.
           rf"  group style={{group size={len(panels)} by 1, horizontal sep=0.6cm, yticklabels at=edge left}},",
           rf"  scale only axis, width={0.205 if len(panels) == 3 else 0.33}\textwidth, height={0.26 * len(names) + 0.4:.1f}cm,",
           rf"  ymin=0.4, ymax={len(names) + 0.6}, ytick={{1,...,{len(names)}}}, yticklabels={{{labels}}},",
           r"  y tick label style={font=\footnotesize, text=vizText}, ytick style={draw=none},",
           r"  x tick label style={font=\footnotesize, text=vizMuted}, xlabel style={font=\footnotesize, text=vizMuted},",
           r"  title style={font=\small, text=vizText, align=center}, xlabel={Flagged as AI (\%)},",
           r"  axis line style={vizAxis}, xtick style={vizAxis}, xmajorgrids, grid style={vizGrid},",
           r"]",
           *(line for panel in panels for line in panel),
           r"\end{groupplot}",
           r"\end{tikzpicture}"]
    (out_dir.parent / "figures").mkdir(exist_ok=True)
    (out_dir.parent / "figures" / "flags.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def _write_if_used(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Write a table that the paper may leave out only if paper/main.tex inputs it (the tables of
    earlier drafts: by_length, q1_by_generator, shortcuts, generation, ablation, q2); the numbers
    stay in results/."""
    main = (REPO_ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    if f"tables/{path.stem}" in main:
        path.write_text(text, encoding=encoding)


def write_tables(split: str) -> None:
    """LaTeX tables in paper/tables/ from results/tables/<split>_block_*.json and our_detector_dev.json."""
    out_dir = REPO_ROOT / "paper" / "tables"
    out_dir.mkdir(exist_ok=True)
    config = load("configs/generation.json")
    a = load(f"results/tables/{split}_block_a.json")
    b = load(f"results/tables/{split}_block_b.json")
    if a:
        rows, by_gen_rows = [], []
        order = sorted((n for n in a if n not in ABLATION_ONLY), key=ours_last)
        generators = sorted({g for r in a.values() for g in ((r.get("cs") or {}).get("by_generator") or {})})
        held_out = any(r.get("held_out_generator") for r in a.values())  # test split only
        for name in order:
            r = a[name]
            tr = r.get("transfer_mono_threshold_to_cs") or {}
            diff = r.get("cs_minus_mono") or {}
            within = f"{signed(diff.get('mean_over_generators'))} & " if len(generators) > 1 else ""
            q2 = ""
            if b:
                q2 = "".join(f" & {q2_cell((b.get(name) or {}).get(k))}"
                             for k in ("human_original_vs_translation", "ai_topic_vs_mono_rewrite"))
            rows.append(f"{pretty(name)} & {cell(r.get('cs'))} & {cell(r.get('mono'))} & {delta_cell(diff.get('all'))} & "
                        f"{within}{fmt_float(tr.get('fpr'))} & {fmt_float(tr.get('recall'))}{q2} \\\\")
            cells = []
            for g in generators:
                for cond in ("cs", "mono"):
                    cells.append(auroc_only(((r.get(cond) or {}).get("by_generator") or {}).get(g)))
                cells.append(delta_cell(diff.get(g)))
            if held_out:
                cells.append(auroc_only(r.get("held_out_generator")))
            by_gen_rows.append(f"{pretty(name)} & " + " & ".join(cells) + r" \\")
        bands = list(next((r["cs"]["by_length"] for r in a.values() if (r.get("cs") or {}).get("by_length")), {}))
        if bands:
            length_rows = []
            for name in order:
                r = a[name]
                cells = [fmt_float((((r.get(cond) or {}).get("by_length") or {}).get(band) or {}).get("auroc"))
                         for cond in ("cs", "mono") for band in bands]
                length_rows.append(f"{pretty(name)} & " + " & ".join(cells) + r" \\")
            span = len(bands)
            _write_if_used(out_dir / "by_length.tex", "\n".join([
                r"\begin{tabular}{@{}l" + "c" * (2 * span) + r"@{}}", r"\toprule",
                rf" & \multicolumn{{{span}}}{{c}}{{Code-switched}} & \multicolumn{{{span}}}{{c}}{{Chinese-only}} \\",
                rf"\cmidrule(lr){{2-{1 + span}}}\cmidrule(lr){{{2 + span}-{1 + 2 * span}}}",
                "Detector & " + " & ".join([b.replace("-", "--") for b in bands] * 2) + r" \\", r"\midrule",
                *length_rows, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")
        within_head = r"$\Delta$ within gen. & " if len(generators) > 1 else ""
        n_q1 = 5 + (1 if within_head else 0)
        top = ([rf" & \multicolumn{{{n_q1}}}{{c}}{{Q1: Block A}} & \multicolumn{{2}}{{c}}{{Q2: Block B, $\Delta$ median}} \\",
                rf"\cmidrule(lr){{2-{1 + n_q1}}}\cmidrule(lr){{{2 + n_q1}-{3 + n_q1}}}"] if b else [])
        (out_dir / "q1.tex").write_text("\n".join([
            r"\begin{tabular}{@{}l" + "c" * (n_q1 + (2 if b else 0)) + r"@{}}", r"\toprule", *top,
            r"Detector & AUROC cs & AUROC mono & $\Delta$ (cs $-$ mono) & " + within_head +
            r"FPR$_{\rightarrow cs}$ & Recall$_{\rightarrow cs}$" + (r" & human & AI" if b else "") + r" \\", r"\midrule",
            *rows, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")
        if generators and config:
            names = [config["models"].get(g, {}).get("display", g) for g in generators]
            header = " & ".join(rf"\multicolumn{{3}}{{c}}{{{n}}}" for n in names)
            rules = "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(names)))
            sub = " & ".join(["cs & mono & $\\Delta$"] * len(names))
            if held_out:
                held_name = config["models"].get(config.get("held_out"), {}).get("display", "held out")
                header += rf" & {held_name}"
                rules += rf"\cmidrule(lr){{{2 + 3 * len(names)}-{2 + 3 * len(names)}}}"
                sub += r" & cs (held out)"
            _write_if_used(out_dir / "q1_by_generator.tex", "\n".join([
                r"\begin{tabular}{@{}l" + "ccc" * len(names) + ("c" if held_out else "") + r"@{}}", r"\toprule",
                rf" & {header} \\", rules,
                f"Detector & {sub}" + r" \\", r"\midrule",
                *by_gen_rows, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")
    if b:
        write_flags_figure(b, load("results/tables/attack.json"), out_dir)
        rows = []
        for name in sorted((n for n in b if n not in ABLATION_ONLY), key=ours_last):
            h, ai = b[name].get("human_original_vs_translation"), b[name].get("ai_topic_vs_mono_rewrite")

            def pair(e):
                if not e:
                    return "-- & --"
                return (f"{signed(e['scores']['median_difference'])} & "
                        f"{e['scores'].get('p_holm', e['scores']['p_value']):.2g}")
            rows.append(f"{pretty(name)} & {pair(h)} & {pair(ai)} \\\\")
        _write_if_used(out_dir / "q2.tex", "\n".join([
            r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
            r" & \multicolumn{2}{c}{Human pairs} & \multicolumn{2}{c}{AI pairs} \\",
            r"Detector & $\Delta$ median & $p_{\text{Holm}}$ & $\Delta$ median & $p_{\text{Holm}}$ \\", r"\midrule",
            *rows, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")
    ours = load("results/tables/our_detector_dev.json")
    if ours:
        # Dev numbers from our_detector.py; after the final run also the test AUROC of each scored
        # configuration (the probes and the majority class are dev checks only).
        test = (a or {}) if split == "test" else {}
        rows = []
        for entry in ABLATION_ROWS:
            if entry is None:
                rows.append(r"\midrule")
            elif entry[0] in ours:
                r = ours[entry[0]]
                row = f"{entry[1]} & {fmt_float(r.get('dev_auroc_cs'))} & {fmt_float(r.get('dev_auroc_mono'))}"
                if test:
                    score = "perplexity_trigram" if entry[0] == "perplexity" else "maxent_" + entry[0].replace("+", "_")
                    t = test.get(score) or {}
                    row += (f" & {fmt_float((t.get('cs') or {}).get('auroc'), 2) if t else '--'}"
                            f" & {fmt_float((t.get('mono') or {}).get('auroc'), 2) if t else '--'}")
                rows.append(row + r" \\")
        head = ([r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
                 r" & \multicolumn{2}{c}{Dev} & \multicolumn{2}{c}{Test} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
                 r"Features & cs & mono & cs & mono \\"] if test else
                [r"\begin{tabular}{@{}lcc@{}}", r"\toprule", r"Features & AUROC cs & AUROC mono \\"])
        _write_if_used(out_dir / "ablation.tex", "\n".join([
            *head, r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")
    probes = load("results/tables/shortcut_probes.json")
    if probes:
        variants = ("raw", "no_typography", "normalized")
        rows = []
        for key, label in (("probe_length", "Probe: length"), ("probe_format", "Probe: format"),
                           ("probe_english_share", "Probe: English share"), ("G1", "G1 (n-grams)")):
            cells = []
            for v in variants:
                e = probes["dev"].get(v, {}).get(key, {})
                cells.append(f"{fmt_float(e.get('dev_auroc_cs'))} & {fmt_float(e.get('dev_auroc_mono'))}")
            rows.append(f"{label} & " + " & ".join(cells) + r" \\")
        _write_if_used(out_dir / "shortcuts.tex", "\n".join([
            r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
            r" & \multicolumn{2}{c}{Raw} & \multicolumn{2}{c}{No typography} & \multicolumn{2}{c}{Normalized} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
            r"Classifier & cs & mono & cs & mono & cs & mono \\", r"\midrule",
            *rows, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")
    rates = load("results/tables/generation_rates.json")
    config = load("configs/generation.json")
    if rates and config:
        order = [config["describer"], *config["generators"], config["held_out"]]
        steps = {"describe": "describe", "write": "write", "rewrite": "rewrite", "held_out": "write"}

        def position(key):
            step, block, model = key.split("/")
            return (step != "describe", order.index(model) if model in order else len(order),
                    list(steps).index(step), block)
        rows = []
        for key in sorted(rates["table"], key=position):
            step, block, model = key.split("/")
            e = rates["table"][key]
            name = config["models"].get(model, {}).get("display", model).replace("-Instruct", "")
            rows.append(f"{name} & {steps[step]}, {block} & {fmt_int(e['groups'])} & {fmt_int(e['accepted_groups'])} & "
                        f"{pct(e.get('collapse_rate'))} & {pct(e.get('not_mono_rate'))} \\\\")
        _write_if_used(out_dir / "generation.tex", "\n".join([
            r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
            r"Model & Pass, block & Groups & Accepted & Collapse & Not mono \\", r"\midrule",
            *rows, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
