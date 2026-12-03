# Independent v2 development cross-check

Executed 30 November 2026 against source snapshot `260c505` and the shared 30 November core package.

**Development diagnostics only. These are Levi’s independent implementation, not the team’s final v2 detector results.**

## Data and settings

- Official balanced v2 training selection: 23,226 texts (11,613 human; 11,613 AI).
- Official in-domain development selection: 14,009 texts (6,207 human; 7,802 AI).
- Selected train/dev ID hashes match the prior input audit. No shared IDs, group IDs or exact texts. This does not certify absence of near duplicates or author leakage.
- Frozen stored tokens and supplied trigram LM; LM reused without fitting. Core files verified against manifest.
- L2 fixed at 0.01 before scoring; no hyperparameter sweep. All seven optimizations converged under the existing solver tolerances.
- AI logits are the ranking scores. Vocabulary, IDF and scaling are learned on train only.
- Test records were discarded by the input loader and never featurized or scored. No main pipeline output was changed.

## AUROC

| Configuration | Pooled dev | Mean across AI families | Code-switched dev | Monolingual dev |
|---|---:|---:|---:|---:|
| G1 | 0.8638 | 0.8678 | 0.9295 | 0.8412 |
| G1+G2 | 0.6258 | 0.6086 | 0.6443 | 0.6190 |
| G1+G2+G3 | 0.6594 | 0.6475 | 0.7733 | 0.6198 |
| G3 | 0.5852 | 0.5925 | 0.7384 | 0.5112 |
| length | 0.5181 | 0.5039 | 0.5120 | 0.5503 |
| format | 0.6261 | 0.6281 | 0.7161 | 0.6268 |
| english_share | 0.4787 | 0.4686 | 0.5445 | 0.5242 |

Each family AUROC compares that family’s AI texts against all dev human texts, following the main v2 aggregation. Condition comparisons are not content-matched causal tests.

## Platform breakdown

| Configuration | Weibo | Reddit | Xiaohongshu | LCCC |
|---|---:|---:|---:|---:|
| G1 | 0.9448 | 0.9055 | 0.7809 | 0.8687 |
| G1+G2 | 0.6925 | 0.6146 | 0.5688 | 0.6766 |
| G1+G2+G3 | 0.7629 | 0.6931 | 0.5685 | 0.6707 |
| G3 | 0.6713 | 0.6300 | 0.5180 | 0.4971 |
| length | 0.4834 | 0.4780 | 0.5862 | 0.4391 |
| format | 0.6913 | 0.6094 | 0.6063 | 0.5990 |
| english_share | 0.5174 | 0.5144 | 0.5222 | 0.4971 |

## Interpretation and error diagnostics

G1 performs best among these fixed-setting configurations. Adding G2 reduces pooled dev AUROC; adding G3 to G1+G2 partly recovers it. This does not establish that LM or switching features are intrinsically harmful. The lexical vectors are unit-normalized, numeric features are scaled separately, and one fixed L2 penalizes the combined representation. Feature scale, regularization and implementation differences are plausible explanations that this experiment does not isolate.

The formatting-only probe reaches 0.6261 overall and 0.7161 on code-switched dev texts. This identifies formatting as a useful source of label information in this dataset, not proof that the main model relies on it. Length and English-share probes are near chance overall. G3 reaches 0.7384 within code-switched dev but only 0.5112 within monolingual dev.

G1 varies substantially across platforms (Weibo 0.9448 versus Xiaohongshu 0.7809). These are in-domain platform slices, not an unseen-platform evaluation.

For a diagnostic operating point, the report applies the main pipeline’s equal-platform human weighting and 5% dev false-positive calibration. Thresholds are calibrated and evaluated on the same dev data; they are not final held-out operating characteristics.

| Configuration | AI precision | AI recall | AI F1 | Accuracy | Human false positives | AI false negatives |
|---|---:|---:|---:|---:|---:|---:|
| G1 | 0.9252 | 0.5579 | 0.6961 | 0.7287 | 352 | 3449 |
| G1+G2 | 0.6901 | 0.0868 | 0.1542 | 0.4697 | 304 | 7125 |
| G1+G2+G3 | 0.7696 | 0.1109 | 0.1938 | 0.4863 | 259 | 6937 |
| G3 | 0.8035 | 0.1011 | 0.1796 | 0.4856 | 193 | 7013 |
| length | 0.5670 | 0.0586 | 0.1062 | 0.4508 | 349 | 7345 |
| format | 0.6544 | 0.0866 | 0.1530 | 0.4658 | 357 | 7126 |
| english_share | 0.0000 | 0.0000 | 0.0000 | 0.4431 | 0 | 7802 |

For the full model, dev human false-positive rates are 4.75% on code-switched text and 4.04% on monolingual text. AI recall is 21.88% and 6.96%, respectively. Under this conservative operating point, missed AI samples dominate the error count. These slices differ in composition, so the gap cannot be attributed solely to switching.

## Reproduce and artifacts

```sh
python scripts/run_levi_v2.py --output cache/levi_v2_2026-11-30
python scripts/report_levi_v2.py --run cache/levi_v2_2026-11-30 --output results/levi/v2_dev_fixed_l2
```

Choose fresh output paths when rerunning. `results/levi/v2_dev_fixed_l2/` contains aggregate summary, operating-point diagnostics and a manifest of input/source hashes and package versions. Per-record scores stay in ignored local `cache/levi_v2_2026-11-30/`; no post text is exported. `results/levi/v2_input_audit.json` records package and data readiness checks.

## Remaining team dependency

The source snapshot includes no main v2 dev/final score files. Once Lewis shares them, compare identical IDs and distinguish fixed-L2 independent results from the main detector’s tuned results. Final test scoring remains with the shared team run. Do not replace final-paper tables with these diagnostics or claim statistical significance from these differences.

## Validation

The complete local repository test suite passed: **210 passed**. The v2 loader
regression test compares selected IDs with the official sampler and verifies test
rows are discarded. Guard tests reject train/dev contamination and held-out
training generators. All seven real-data optimizations completed. Rebuilding the
aggregate report from saved development scores reproduced all three JSON outputs
byte-for-byte; source inputs were checked against the training-run hashes.
