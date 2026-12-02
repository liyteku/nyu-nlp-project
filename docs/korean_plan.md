# Block C: Korean–English (owner: James)

Written on 30 November 2026, before any Korean comment was screened or generated. Configuration: [configs/korean.json](../configs/korean.json). The design follows [research_plan.md](research_plan.md), sections 5.4–5.6 (Block C was planned there and deferred on 26 November); what is new is marked **addition**.

## Why

Every result so far is Chinese–English. Block C asks whether they hold for a second pair: do detectors separate human from AI Korean comments with English words, compared with Korean-only comments (Q1), and how far does our own detector get (Q3)? Korean is a harder case for the level rule: Korean writers usually spell English words in Hangul (데드라인), and when they use Latin letters, they often attach a Korean ending (deadline이라서).

## Data

| Source | What | Date used | License |
|---|---|---|---|
| BEEP! | Entertainment-news comments (unlabeled part) | 2020-07 | CC BY-SA 4.0 |
| NSMC | Naver film reviews | 2016-06 | CC0 |
| KOTE | Comments from several platforms | 2022-05 | MIT |

All are older than ChatGPT, so they are human for the answer key. In the raw files about 1.3–2% of comments contain a Latin-letter word; most are names, titles, acronyms and lyrics, not code-switching. BEEP! was collected for hate-speech research and its unlabeled part has no labels: offensive comments can enter Block C. A model that refuses one is rejected three times and the group is dropped, as in the plan (section 5.7); the refusal rate is reported.

## Steps and scripts

| Step | Script | Writes |
|---|---|---|
| 1. Gate | `ko_gate.py sample`, then screen by hand, then `ko_gate.py decide` | `data/annotation/ko_gate.xlsx`; `results/korean/gate.json` |
| 2. Rule and checks | `csdetect/korean/` (`rule.py`, `clean.py`), `tests/test_korean.py` | |
| 3. Block C | `ko_build.py` | `data/processed/ko/`; `results/korean/data.json` |
| 4. AI comments | `ko_generate.py --pilot`, read them, then `ko_generate.py` | `data/processed/ko/ai_*.jsonl` |
| 5. Detectors | `ko_train_lm.py`; `ko_detector.py`; `ko_score.py --split dev` (GPU) | `results/korean/scores/` |
| 6. Results | `ko_evaluate.py --split dev`; once, at the end, the test split with `--final` | `results/korean/eval_*.md` |

**1. The gate** (fixed in the plan): 300 random candidates, a third per source, screened by hand on the plan's levels. At least 100 at level 1 or 2: Block C goes ahead. Fewer: it is dropped, and the counts are the result. The rule's own levels are kept out of the sheet so they cannot sway the screener; `decide` reports how well the rule agrees with the screener (kappa), since the rule then picks Block C.

**2. The Korean level rule** (`csdetect.korean.rule`, version ko1) wraps the frozen Chinese rule (v4) instead of changing it: a token such as deadline이라서 is split into its Latin part, which goes through the same English-word test, and counts as level 2 (plan, section 5.4); a Korean stoplist removes broadcasters, agencies, idol groups and platforms written in lower case (sbs, jyp, bts, sns, ost). Block C's filters: 15–200 characters, at least 4 Hangul syllables, not mostly English, no Chinese characters, no numbered lists (song charts).

**3. Block C**: 600 code-switched groups (rule level 1–2), no source above half, each with a Korean-only comment of the same source and nearest length (no Latin letter at all), split 1/3 dev and 2/3 test by group. **Addition:** a training pool of another 600 + 600 groups, drawn the same way from what is left, with no split, to train our detector; the plan had Block C for evaluation only. Every other usable comment trains the Korean trigram LM.

**4. AI comments**: the plan's two-step `topic` method with Korean prompts (version k1: the shared drafts plus an upper length limit). DeepSeek-V4.1-Flash describes each human comment in one Korean sentence without English; DeepSeek-V4.1-Flash or Qwen3.8-Flash (half the groups each) writes a new comment. The same checks as for the human side; at most three attempts; outputs are never edited. Run the pilot (5 groups per set and condition) and read every output before the full run. Human comments go to OpenRouter's paid API only.

**5. Detectors**: zero-shot detectors with Qwen2.5-1.5B (multilingual; ERNIE is left out); the Chinese and English classifiers as "wrong language" baselines; XDAC, a Korean detector, if its access request is granted in time; our maxent detector (`scripts/our_detector.py`'s features, unchanged), trained on the training pool, with its ablation and the shortcut probes.

**6. Results**: AUROC on code-switched and Korean-only comments with group-bootstrap intervals; at the threshold that flags 5% of the dev Korean-only human comments, the share of human code-switched comments flagged (false accusations) and of AI comments caught.

## Rules that hold

- Provenance comes only from where a comment came from; detectors see only `detector_input`.
- Groups never cross splits; the test files are opened once, after every score on dev is frozen.
- The same `normalize` runs on human and AI comments; AI outputs are rejected, never edited.
- Nothing under `data/` or `models/`, and no key, goes into git. `results/korean/` holds only counts, scores by id and tables.

## Limits to report

- Korean–English here means Korean comments with English words in Latin letters, mostly single words; English spelled in Hangul is invisible to the rule.
- One screener for the gate (the plan hoped for a second Korean–English bilingual).
- Two generators of two families; no held-out generator.
- The dates are per corpus, not per comment.

## Deviation, 1 December 2026: the gate failed; Block C continues as an exploratory study

Written before Block C was built and before any detector was run on Korean text. To be agreed with the team.

**The gate failed.** 300 random candidates (comments with a Latin word, a third per source) were screened by hand. In the first pass the screener counted lowercase acronyms with a Korean ending (`sns에`, `ost랑`, `cctv부터`) as code-switching, which gave 159 at level 1 or 2. That is against the written definition (acronyms are level 0, as for Chinese), so the screener re-rated those comments under the definition before the result was used: 74 comments moved to level 0 (67 with acronyms only, 7 more decided one by one). Result: **85 of 300 at level 1 or 2** (BEEP! 18, NSMC 31, KOTE 36; minimum 100), so by section 5.6 of the plan Block C is dropped (`results/korean/gate.json`; the first-pass sheet is kept as `ko_gate_before_acronyms.xlsx`). Agreement between the rule (ko1) and the screener: yes/no kappa 0.56. What the gate shows is itself a result: only about 28% of Korean comments with Latin letters contain real English; most of the rest are acronyms, names and titles (H.O.T., g.o.d, SKY 캐슬), and English is usually written in Hangul.

**Why we continue anyway.** The gate asked whether the rule's picks would be clean enough to use unchecked. The question of Block C (are human Korean–English code-switchers flagged more often than Korean-only writers?) needs something else: enough comments that are certainly code-switched. The corpora have about 4,000 comments the rule calls code-switched, so we verify them by hand instead of trusting the rule. A second gate sample was drawn (`ko_gate_2.xlsx`) and deliberately **not rated**: it would measure the same rate again, and redrawing until a gate passes is not allowed.

**Hand verification** (`scripts/ko_verify.py`). Random comments the rule puts at level 1 or 2 (never one already rated), rated by the same screener with the gate's definitions and without the rule's level; only comments rated 1 or 2 can enter Block C as code-switched. Each batch's size is written to `results/korean/verify_<n>_plan.json` before rating.

| Batch | Planned | Rated | Verified (1 or 2) | Rule correct |
|---|---|---|---|---|
| 1 | 400 | 400 | 341 | 85% (BEEP! 79%, NSMC 95%, KOTE 81%) |
| 2 | 400 | 200 (cut short for time, recorded before any detector ran; rows are in random order) | 153 | 80% |
| **Total** | | **600** | **494** | **82%** (Chinese rule, final check: 80.4%) |

In batch 1 the screener re-checked five comments flagged as names or titles (UFC, SKY 캐슬) and set them to 0; the first-pass sheet is kept.

**New design of Block C.** Three groups of human comments, plus AI comments:

1. *Code-switched*: the 494 verified comments.
2. *Latin acronyms only* (control): comments whose only Latin words are acronyms (rated 0 in the gate, topped up the same way). Separates the effect of Latin letters from that of English.
3. *Korean-only*: for each verified comment, a comment of the same source and nearest length with no Latin letter.

Groups are split 1/3 dev and 2/3 test, as before. The main result: at the threshold that flags 5% of the dev Korean-only human comments, the share of each human group flagged, with group-bootstrap intervals and a paired test (code-switched against its matched Korean-only comment). AI comments (the `topic` method, one per human comment) show whether each detector works on Korean at all (AUROC); the rule-picked training pool is unchanged.

**Pilot of the AI comments** (30 groups from verified comments, 1 December; read and rated by the screener, `ko_pilot_read.xlsx`). The code-switched outputs all contain real English words (funny, effort, not my style, control/experience), and the Korean-only ones none. Naturalness (1–3): code-switched 1.8, Korean-only 2.0; two code-switched outputs have grammar slips (`part은`, `heal이야`), kept as they are and reported. One output described a comment instead of writing one (`…모르겠다는 투로 특정 대상을 비판합니다`): a check for this was added (`clean.DESCRIPTION_KO`; it matches 8 of 2.27 million human comments) and the output was regenerated. **The prompts are frozen as k1.**

**Data fix found on the way.** BEEP! contains 7,984 copies of Naver's notice for a hidden comment (`클린봇이 부적절한 표현을 감지한 댓글입니다.`), which passed every filter and could have been drawn as human Korean-only comments; they are now excluded (`rule.block_c_reasons`, reason "placeholder").

**How it is reported.** Block C is presented as an exploratory extension after a failed gate, with the gate's counts, this note, and the verification numbers. One screener; two generator families; English written in Hangul is invisible to the rule.

## Freeze before the test run, 2 December 2026

Every dev score was computed and checked (`results/korean/eval_dev.md`); nothing below changes after this point. Frozen: Block C as built (`results/korean/data.json`), the AI comments (prompts k1, DeepSeek-V4.1-Flash and Qwen3.8-Flash), the Korean trigram LM (Kneser-Ney, Ney discounts), our maxent detector and its ablation (L2 chosen on dev), and the off-the-shelf detectors: the six zero-shot scores with Qwen2.5-1.5B and its Instruct model, AIGC short, HC3 and desklib (run on Apple MPS, bfloat16, instead of CUDA; XDAC not used, access not granted). Two scores run against the expected direction on dev (desklib, HC3: human comments score higher than AI ones); they are kept as they are, not flipped. The threshold for every detector is the one that flags 5% of the dev Korean-only human comments. The test split is scored once with `--final` (approved by James on 2 December), and its numbers are reported whatever they are.
