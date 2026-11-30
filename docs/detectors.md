# Detectors

The existing detectors we evaluate ([research_plan.md](research_plan.md), section 7), and where our own detectors are described. We run the existing ones as they are: none is trained or tuned on our data. Their code is in `csdetect/offtheshelf/`; `scripts/score_detectors.py` runs them. The notes below were checked on 18–26 November 2026.

## Conventions

- Every score is turned so that **higher means more AI-like**. Some raw scores go the other way (Binoculars is lower for AI text). `scripts/score_detectors.py --split dev` records, for every score, the mean over human and over AI dev texts in `results/scores/meta.json` (`direction_check_dev`, with how many texts got a score) and warns when the human mean is higher. A detector that is simply wrong on our data also shows up there, so a warning is a result to look at, not a reason to flip the sign.
- Checked on 26 November, on 100 human and 100 AI texts of the Block A train split: `chatgpt-detector-roberta-chinese` labels its outputs Human (0) and ChatGPT (1); `AIGC_detector_zhv3short` has no labels in its config, and output 1 is the AI class (its mean was higher on the AI texts).
- A detector that returns nothing for a text gives `null`, and we report coverage (the share of texts scored).
- Thresholds are set on our dev split. Published thresholds do not carry over.
- Scores are saved by record id in `results/scores/<detector>.jsonl`. Per-word model outputs go to `cache/`, which is not in git.

## The detectors we run

| Kind | Detector | Why |
|---|---|---|
| Zero-shot | Log-likelihood, log-rank, entropy, LRR | The cheapest standard baselines |
| Zero-shot | Fast-DetectGPT (analytic) | The standard strong baseline in every benchmark |
| Zero-shot | Binoculars | The most cited low-false-positive method; tests whether its strength on English carries over |
| Open classifier | `Hello-SimpleAI/chatgpt-detector-roberta-chinese` (HC3) | The best ready-made detector on Chinese social-media posts in MultiSocial |
| Open classifier | `yuchuantian/AIGC_detector_zhv3short` (AIGC short) | Released in 2025 for short Chinese texts and newer generators. The model card is empty and the config has no labels; output 1 is the AI class (checked, see above) |
| Open classifier | `desklib/ai-text-detector-v1.01` | English-trained: our "wrong language" baseline |

Every zero-shot score is computed with two scoring families (decided 26 November, [HANDOVER.md](../HANDOVER.md), section 3, item 2): `Qwen/Qwen2.5-1.5B` with `-Instruct` as the Binoculars performer, and `baidu/ERNIE-4.5-0.3B-Base-PT` with `ERNIE-4.5-0.3B-PT`. ERNIE belongs to no generator's family; Qwen does to one of Q4's local generators.

**Language-aware variant (Q4, exploratory).** `csdetect/offtheshelf/token_stats.py` recomputes each zero-shot score from the same forward passes, leaving out the tokens that contain a Latin letter (and, in a second variant, also the token after each run of them). A text without Latin letters gets the same score as before, so thresholds set on Chinese-only posts carry over unchanged. With every token kept, the scores equal those of `zero_shot.py`; `scripts/attack.py tokens` checks this on every text it scores.

Reference code for the zero-shot scores: <https://github.com/baoguangsheng/fast-detect-gpt> (MIT) and <https://github.com/ahans30/Binoculars> (BSD-3-Clause).

## Our detectors

- **The maxent detector** (Q3, built with course methods): a word trigram LM with Kneser–Ney smoothing (`csdetect/lm/trigram.py`) and a logistic-regression classifier fitted by our own L-BFGS (`csdetect/detector/`), with n-gram, surprisal and code-switching features; `scripts/our_detector.py` trains it, runs the ablation, the baselines and the probes.
- **The fine-tuned detector** (Q3): AIGC short's encoder fine-tuned on Block A's training split and the extra data of the detector lab; `scripts/detector_lab.py` trains its variants, runs the battery of dev checks and applies the freeze rule. Every variant, result and lesson is in [detector_iterations.md](detector_iterations.md); the frozen detector is `ensemble_balanced_reviews`.

## Things to know before running

**Zero-shot scoring model.** The published default for Binoculars is a pair of 7-billion-parameter models, which does not fit a 6 GB GPU. `Qwen/Qwen2.5-1.5B` fits and covers our languages, but nobody had published results for it as a scoring model, and the choice of scoring model can change everything (in one preprint on Kazakh, Binoculars reached 0.931 with one pair of models and 0.509 with another). Hence the two scoring families, reported separately. The two 1.5B Qwen models do not fit the GPU together, so Binoculars keeps the observer's distributions for a chunk of texts in CPU memory while the performer runs (`csdetect/offtheshelf/zero_shot.py`). The Fast-DetectGPT loading code turns on half precision only for the model names it knows; for our models the data type is set by hand.

## What published results led us to expect

Written before any of our results.

| Setting | Zero-shot or ready-made | Trained on the same kind of data |
|---|---|---|
| Social-media posts in 22 languages, AUROC (MultiSocial) | LRR 0.7464, Fast-DetectGPT 0.7418, Binoculars 0.7248 | mDeBERTa-v3-base 0.9544, Llama-3-8b 0.9769 |
| Korean news comments of about 11 words, F1 (XDAC) | Log-likelihood 77.1, Fast-DetectGPT 71.8, Binoculars 62.3 | XDAC 98.5 |

## Tools we left out

| Tool | Reason |
|---|---|
| Commercial detectors with a public API (Pangram, GPTZero, Copyleaks, Originality.ai, Sapling, Winston AI, ZeroGPT) | Made for documents: they require at least 50 words (Pangram) or 150–350 characters, while our posts and comments have a median of about 44 characters; some terms forbid automated use or publishing benchmark results. Decided on 30 November 2026 not to test them (the paper's limitations say so) |
| Chinese cloud moderation services with AI-generation checks (Tencent Cloud, Alibaba Cloud) | They accept short comments, but need an enterprise account; left to future work |
| Turnitin | No public API |
| DetectGPT, NPR | About 50 rewrites of every text; too slow |
| DNA-GPT | Tested only on texts of 1,000–2,000 characters |
| RADAR, SuperAnnotate and other English-only classifiers | Add little beyond Desklib |
| A detector fine-tuned by MULTITuDE or MultiSocial | No public weights; their data is request-only |
| XDAC (Korean) | For Block C, Korean–English, which was not built |
