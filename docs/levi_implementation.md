# Levi: implementation and handoff (23 November 2026)

> **Where this code lives now.** When pull request #1 was merged (30 November 2026), the project's own detector had been built and run in `csdetect/detector/`, so this implementation moved to `csdetect/levi/` (`features.py`, `classifier.py`, `experiments.py`), with its tests in `tests/test_levi_detector.py` and its entry point `scripts/run_levi_experiments.py`. It needs scikit-learn and joblib (`pip install -r requirements-tested.txt`); without them its tests are skipped.

Implemented from upstream snapshot c1b87f1 and integrated with main 9f9adaa (25 November). This is implementation progress,
not evidence about detector quality. No real train/dev data or trained trigram LM
was available. The test split has not been evaluated. Remaining group components
are not represented as complete.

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

## Run

From the repository root:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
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
Compute the hash with `csdetect.detector.experiments.token_digest(tokens)`;
provide one finite nonnegative surprisal in bits per input token, without EOS.
Document the LM training corpus and confirm it excludes evaluation groups.
The hash checks token alignment, not the truth of the training description.
Alternatively, library callers can pass Lewis’s frozen `TrigramLM` directly to
`extract_features(text, tokens, lm, groups)`.

Outputs: `dev_scores.jsonl`, `dev_summary.csv`, `manifest.json`, and locally saved
`models.joblib` (load only model files you trust). The manifest records detector source
hashes; `requirements-tested.txt` records the exact tested environment. Scores increase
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

## Dependencies from teammates

Lewis: frozen train/dev JSONL, normalization/tokenizer version, group/split manifest,
near-duplicate checks; frozen LM or the cache above with training provenance.
James: matching cleaned topic AI outputs, exact generator IDs and prompt versions,
rejection/regeneration logs. Do not mix paraphrase variants into the primary training run.
Gunn: shared score/threshold/statistics integration and final test evaluation.
Levi + bilingual team: annotation audit before changing language rules, inspect probe
errors on dev, then freeze features/settings and generate the real ablation table.

Until these inputs arrive, real ablation scores are pending. Synthetic fixtures in
`tests/test_detector.py` validate software only; they are not a research dataset.
