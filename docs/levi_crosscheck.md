# Independent maxent cross-check: scope and handoff

Prepared 30 November 2026 against upstream `260c505d5d549cecdc31a92c7bd4fcf4d2cbf5b9`.
The v2 development cross-check is documented in `levi_v2_results.md`.
The comparison below explains why it is an independent implementation check,
not an exact numerical replication of the main pipeline.

## What the two implementations share

Both classify human versus AI text with binary logistic regression, minimizing mean
log loss plus L2 regularization on the weights, not the intercept. Both learn
preprocessing from training data. G1 describes lexical patterns, G2 summarizes
trigram surprisal, and G3 describes script-based language mixing. Provenance is the
supervised target and must never be a feature. Language tags are separate,
deterministic script proxies rather than human/AI labels.

## Differences to preserve and report

| Component | Main pipeline (`scripts/our_detector.py`, `csdetect/detector/`) | Independent version (`csdetect/levi/`) |
|---|---|---|
| Optimizer | NumPy implementation of L-BFGS | Explicit loss/gradient with SciPy L-BFGS-B |
| G1 counts | Character 1–3, lowercased word 1–2 | Character 1–3, case-sensitive word 1–2, JSON-encoded boundaries |
| Term frequency | `1 + log(count)` | Raw counts via default `TfidfTransformer` |
| Vocabulary | `min_df=2`, at most 50,000 features | All training features; no min-df or cap |
| IDF / row norm | Smoothed IDF, unit L2 row norm | Smoothed IDF, unit L2 row norm |
| Dense scaling | Subtract training mean and divide by training SD | Divide by training SD without centering |
| English spans | Punctuation removed before finding language spans | Punctuation breaks English spans |
| First switch | Position among language tokens; absent = 1 | Position among all tokens; absent = -1 |
| Surprisal gap | Missing gap = 0 | Missing gap = 0 plus availability flag |
| Length probe | Character/token counts and log character count | Character/token counts |
| Format probe | Individual punctuation counts plus several format indicators | Total Unicode punctuation, whitespace and adjacent repeated-character counts |
| L2 choice | v2 selects from a five-value grid using dev mean-family AUROC | Fixed 0.01 before seeing dev scores |
| Selection | v2 balanced multi-platform training; in-domain dev | New v2 runner calls the same official selection function; legacy Block A runner is unchanged |

Consequently, a difference in AUROC is not an optimizer-only comparison. First
compare input IDs and labels; then distinguish preprocessing, feature definitions,
regularization and optimization. Do not silently change one implementation to make
it agree with the other. For an optimizer-only check, feed exactly the same matrix,
labels and L2 value to both solvers and compare objective values and predictions.

## Current v2 protocol

The shared 30 November package was verified against the supplied SHA-256 values;
all 100 core members were checked against the manifest. The new v2 entry point
uses the official balanced training selection (23,226 texts) and in-domain dev
selection (14,009 texts). Its selected-ID hashes match the independent input audit.
Both splits contain stored tokens, with no shared IDs, groups or exact texts.
The frozen trigram LM is reused without training; no generator calls are needed.

All seven configurations use fixed L2=.01. This is deliberately documented as a
fixed-setting diagnostic, not a dev-tuned competitor to the main pipeline.
Per-family AUROC uses each family's AI texts against all dev human texts, matching
the main script's aggregation definition. The independent runner uses logits for
ranking, so saturated sigmoid probabilities do not introduce ranking ties.

No test records are featurized or scored. Main v2 final scores were not present in
this source snapshot, so a numerical comparison against the team's final detector
remains pending. The report contains only v2 development results; Run 2 numbers
are not used in the presentation notes.

## Contribution statement

Levi contributed an independent feature extractor and maxent implementation,
four feature configurations, three shortcut probes, train/dev leakage guards,
software tests, a raw-data audit, and integration documentation. The merged
implementation is retained for cross-checking. Do not attribute the main Run 2
scores, its optimizer implementation or the entire end-to-end pipeline to this
independent code. The independent v2 development cross-check is recorded in `levi_v2_results.md`.
