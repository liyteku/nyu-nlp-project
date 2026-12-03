# Levi: implementation and handoff (updated 30 November 2026)

> **Where this code lives now.** When pull request #1 was merged (30 November 2026), the project's own detector had been built and run in `csdetect/detector/`, so this implementation moved to `csdetect/levi/` (`features.py`, `classifier.py`, `experiments.py`), with its tests in `tests/test_levi_detector.py` and its entry point `scripts/run_levi_experiments.py`. It needs scikit-learn and joblib (`pip install -r requirements-tested.txt`); without them its tests are skipped.

Originally implemented from snapshot c1b87f1 and integrated with 9f9adaa. After the
30 November merge, this code is an independent cross-check, not the implementation
that produced the project's Run 2 tables. The v2 development cross-check uses the shared processed data and frozen LM.
See `levi_v2_results.md` for the executed results and limits. See
[comparison and handoff notes](levi_crosscheck.md) before comparing the two.

## What is ready

- G1 character 1–3 and word 1–2 counts; training-only smoothed TF-IDF and L2 normalization.
- G2 mean, maximum and population variance of token surprisal.
- G3 script-based switching features and switch/non-switch surprisal gap.
- Binary maxent with explicit mean log loss, analytic gradient and L2 penalty.
  SciPy L-BFGS-B is a generic optimizer; no sklearn logistic regression is used.
  Whether the course requires a handwritten optimizer as well remains to be confirmed.
- Four ablations (G1; G1+G2; G1+G2+G3; G3) and length, format, English-share probes.
- Train-only vocabulary, IDF and numeric scaling. Unseen feature names are ignored.
- Validated primary Block A zh-en CS human-original/topic-AI inputs, group and exact-text
  train/dev leakage guards, frozen token checks for cached LM scores.
- Development score export for Gunn, AUROC diagnostics, input hashes and package versions.
  No threshold choice, final test, confidence interval or paired-test claim is made here.

## V2 development run (current workflow)

Use `scripts/run_levi_v2.py` for the final project's data version:

```sh
python scripts/run_levi_v2.py --output cache/levi_v2_2026-11-30
```

This entry point calls the official `v2_lab.training_mix("balanced")`, keeps the
same in-domain dev population, and accepts v2 mono/reply examples. It validates
split membership, token availability, ID/group/exact-text separation and training
generator holdouts. It does not require a human parent for every v2 AI note.
It loads the shared frozen trigram LM and scores the stored tokens directly.
It evaluates all seven configurations with fixed L2=.01, without tuning or test
scoring. It exports logits and aggregate AUROC, including platform, condition and
family breakdowns. Local scores remain in ignored `cache/`; aggregate reports are
safe to review for submission. No main v2 outputs or model files are overwritten.
Mixed source JSONL files contain test records; these are discarded at load time
and never passed to feature extraction or a detector. Output directories must be
new. No final weights are saved by this diagnostic runner.

## Legacy Block A run

From the repository root:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements-tested.txt
.venv/bin/python -m pytest tests/test_levi_detector.py tests/test_levi_runner.py -q
.venv/bin/python scripts/run_levi_experiments.py \
  --train data/processed/train.jsonl --dev data/processed/dev.jsonl \
  --output results/levi-dev-001
```

Default: G1 and the three probes. Each input file must contain only its declared
split, follow the shared schema, include original human records for derived groups,
and store frozen nonempty `tokens`. Do not pass a combined train/dev/test file.
Keep the test file closed until the agreed final evaluation. Output folders must
be new. Run artifacts with record IDs should remain local until reviewed.

For all ablations, add:

```sh
--experiments G1 G1+G2 G1+G2+G3 G3 length format english_share \
--surprisals cache/lm_train_dev.json
```

The LM cache is JSON with `lm_id`, `training_description`, and `records` (an object
keyed by record ID). Each record value contains `token_sha256` and `surprisals`.
Compute the hash with `csdetect.levi.experiments.token_digest(tokens)`;
provide one finite nonnegative surprisal in bits per input token, without EOS.
Document the LM training corpus and confirm it excludes evaluation groups.
The hash checks token alignment, not the truth of the training description.
Alternatively, library callers can pass Lewis’s frozen `TrigramLM` directly to
`extract_features(text, tokens, lm, groups)`.

Outputs: `dev_scores.jsonl`, `dev_summary.csv`, `manifest.json`, and locally saved
`models.joblib` (load only model files you trust). The manifest records detector source
hashes for `csdetect/levi/`, this runner and its shared input/feature helpers; `requirements-tested.txt` records the exact tested environment. Scores increase
with AI probability. Gunn should consume the scores for the shared threshold,
bootstrap and final evaluation workflow. Dev AUROC is diagnostic, not a final
performance claim. Probes above .6 or below .4 are marked for review; small samples
need uncertainty analysis, and a flag alone does not prove a shortcut.

## Definitions and limits to review before freezing features

- Case and whitespace are retained in character grams. Word boundaries use JSON
  encoding, so different token sequences cannot collapse to the same feature key.
- Numeric features use train standard deviation without centering; G1 shares one
  TF-IDF normalization across character and word grams. No class reweighting is applied.
- English share excludes `other`; CMI treats `mixed` as a separate category.
  This is an operational script-based approximation, not validated language annotation.
- English spans are consecutive `en` tokens; punctuation breaks spans. Switch points
  follow the existing shared helper, which skips punctuation. First-switch position
  uses the original zero-based token index divided by token count; absent is -1.
- An unavailable surprisal gap is 0 with a separate availability indicator. Full G3
  always needs LM output; no partial G3 is silently substituted.
- Script rules are unchanged pending the bilingual annotation audit. Names, romanization,
  acronyms and mixed-token endings remain known limitations. Do not tune rules on test.
- Exact-text/group checks do not replace upstream near-duplicate, author or thread checks.
- `l2=.01` is an initial setting, not a tuned result. Any tuning belongs on dev only.

## Inputs for the independent cross-check (original ownership plan)

Lewis: frozen train/dev JSONL, normalization/tokenizer version, group/split manifest,
near-duplicate checks; frozen LM or the cache above with training provenance.
James: matching cleaned topic AI outputs, exact generator IDs and prompt versions,
rejection/regeneration logs. Do not mix paraphrase variants into the primary training run.
Gunn: shared score/threshold/statistics integration and final test evaluation.
Levi + bilingual team: annotation audit before changing language rules, inspect probe
errors on dev, then freeze features/settings and generate the real ablation table.

The v2 package has now supplied the processed inputs and frozen LM. Synthetic fixtures in
`tests/test_levi_detector.py` validate software only; they are not a research dataset.

The example train/dev paths above are interface placeholders, not files distributed
in Git. Run 2 stores human and AI blocks separately; v2 uses a wider sampling plan.
This runner selects only Block A, zh-en, code-switched original/topic records and
does not implement v2's balanced multi-platform sampling or generator holdouts.
Agree on eligible record IDs before preparing inputs. Do not label a run of this
script a replication of the complete v2 experiment. The main LM JSONL cache also
needs a documented conversion to the token-hashed JSON format above; assigning
hashes without verifying the tokens used for scoring does not prove alignment.
