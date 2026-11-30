# results/

Outputs that contain no post text and are safe to publish. Records are referred to by id only.

| Path | What it holds |
|---|---|
| `scores/<detector>.jsonl` | One line per Block A and B record, dev and test: `{"id": ..., "score": ...}`. A higher score always means more AI-like; `null` means the detector gave no score. `scores/meta.json` has each detector's model, date and direction check |
| `scores/attack*/` | The same for Q4's comments (`attack/`), the pilot (`attack_pilot/`), the comments with their English translated back (`attack_back/`) and the two "real person" rewrites (`attack_humanize/`, `attack_humanize_gemma/`) |
| `scores/lab_ensemble_balanced_reviews.jsonl` | The frozen fine-tuned detector, dev and test |
| `tables/dev_*`, `tables/test_*` | `scripts/evaluate.py`: Q1 (`*_block_a.json`), Q2 (`*_block_b.json`), the length-matched check, and a readable summary (`*_summary.md`). `test_lab.json` is the frozen detector's battery on the test halves |
| `tables/attack*` | Q4 (`scripts/attack.py`): the attack, its defenses, the second attack, the pilot and the generation logs' summaries |
| `tables/lab/` | One file per variant of the detector lab (`scripts/detector_lab.py`), dev checks only; [docs/detector_iterations.md](../docs/detector_iterations.md) explains them |
| `tables/` (other) | Our maxent detector on dev (`our_detector_dev.json`), the trigram LM (`lm_perplexity.json`), shortcut probes, English usage, generation rates and the pilot, source counts |
| `final_run_manifest.json` | Run 2's final run on the test split (29 November 2026): the SHA-256 of every frozen file when it started, the steps, and the hashes of the tables it wrote |
| `final_run_manifest_run1.json` | The same for run 1 (26 November 2026), whose AI texts came from small local models ([research_plan.md](../docs/research_plan.md), section 20) |

Scores of the test split were written only by the final runs. After run 2's final run, only post-run tooling changed (`scripts/paper_numbers.py`, `scripts/humanize_attack.py`, `scripts/fetch_all.py`), and two unused stubs and fetchers were removed (`csdetect/offtheshelf/commercial.py`, the Korean fetchers in `scripts/fetch/`); every other frozen file still has the hash in the manifest.
