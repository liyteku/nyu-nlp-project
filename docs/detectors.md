# Off-the-shelf detectors

The existing detectors we evaluate ([research_plan.md](research_plan.md), section 7). We run them as they are: none is trained or tuned on our data. Code stubs are in `csdetect/offtheshelf/`. Everything here was checked on 18 November 2026; prices and model versions change, so check again before running.

## Conventions

- Every score is turned so that **higher means more AI-like**. Some raw scores go the other way (Binoculars is lower for AI text). Confirm each direction on the dev split.
- A detector that returns nothing for a text gives `null`, and we report coverage (the share of texts scored).
- Thresholds are set on our dev split. Published thresholds do not carry over.
- Scores are saved by record id in `results/scores/<detector>.jsonl`. Raw API replies and per-word model outputs go to `cache/`, which is not in git.
- Commercial tools get dev and test texts only.

## Do on day one

1. Request access to the XDAC model on Hugging Face (`keepsteady/XDAC_obs`).
2. Apply for Pangram research credits ([announcement of 6 November 2026](https://www.pangram.com/blog/a-call-for-new-pangram-evaluations)).
3. Create a Sapling API key.

## The detectors we run

| Kind | Detector | Why | Compute or cost |
|---|---|---|---|
| Zero-shot | Log-likelihood, log-rank, entropy, LRR; scoring model `Qwen/Qwen2.5-1.5B` | The cheapest standard baselines; the best zero-shot family on very short Korean comments | One forward pass per text; minutes on a free Colab GPU |
| Zero-shot | Fast-DetectGPT, same scoring model | The standard strong baseline in every benchmark | Same |
| Zero-shot | Binoculars, with `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-1.5B-Instruct` | The most cited low-false-positive method; tests whether its strength on English carries over | Two models of 1.5 billion parameters; about 6 GB of GPU memory |
| Open classifier | `Hello-SimpleAI/chatgpt-detector-roberta-chinese` | The best ready-made detector on Chinese social-media posts in MultiSocial (AUROC 0.81) | BERT-size; free |
| Open classifier | `yuchuantian/AIGC_detector_zhv3short` | Released in 2025 for short Chinese texts and newer generators | Free. The model card is empty: check which output means "AI" on 20 known human and 20 known AI texts |
| Open classifier | `desklib/ai-text-detector-v1.01` | English-trained: our "wrong language" baseline, expected to flag many human posts | Fits a Colab GPU; free |
| Open classifier, Korean | XDAC-D (`keepsteady/XDAC_obs`, code at <https://github.com/airobotlab/XDAC>) | The only public model we found that was trained on short Korean comments | Free; access must be requested; no license stated |
| Commercial | [Sapling](https://sapling.ai/docs/api/detector/) | Cheapest; supports Chinese and Korean; scores short texts (with a low-confidence flag under 500 characters) | 0.005 US dollars per 1,000 characters, 250,000 characters free per month; about 3–8 dollars in total |
| Commercial | [Pangram](https://www.pangram.com/pricing), on a sample of at most 500 posts | Best results in an independent test on short English texts; welcomes outside evaluations | 0.05 dollars per text of up to 100 words, so at most 25 dollars; or free with research credits |

Reference code for the zero-shot scores: <https://github.com/baoguangsheng/fast-detect-gpt> (MIT) and <https://github.com/ahans30/Binoculars> (BSD-3-Clause). Both accept any Hugging Face model as the scoring model.

Total spend, with generation: at most about 43 US dollars.

## Things to know before running

**Zero-shot scoring model.** The published default for Binoculars is a pair of 7-billion-parameter models, which does not fit a free Colab GPU (about 28 GB by our estimate). We use `Qwen/Qwen2.5-1.5B` (Apache-2.0; Chinese, Korean and English) because it fits and covers our languages, but **nobody has published results for it as a scoring model**. The choice of scoring model can change everything: in one study on Kazakh (a preprint), Binoculars reached an AUROC of 0.931 with one pair of models and 0.509 with another. So:

- try a second scoring model on the dev split before fixing the choice (for Korean, `ai-forever/mGPT` lists Korean but not Chinese);
- report the scoring model with every zero-shot result.

The Fast-DetectGPT loading code turns on half precision only for the model names it knows; for our model, set the data type by hand.

**Pangram** asks for at least 50 words and does not say how it counts words in Chinese. Send 20 posts first. If short posts get no score, report coverage only and stop spending.

**Sapling** bills some of its other products at 2.5 times the rate for Chinese, Japanese and Korean text; its detector page does not say whether this applies. That is the reason for the 3–8 dollar range. New subscriptions have a one-time minimum of 5 dollars.

**Model updates.** Sapling changed its default detection model in September and November 2026. Pin the model version, run everything within one week, keep the raw replies, and give the dates in the paper.

## What published results lead us to expect

| Setting | Zero-shot or ready-made | Trained on the same kind of data |
|---|---|---|
| Social-media posts in 22 languages, AUROC (MultiSocial) | LRR 0.7464, Fast-DetectGPT 0.7418, Binoculars 0.7248 | mDeBERTa-v3-base 0.9544, Llama-3-8b 0.9769 |
| Korean news comments of about 11 words, F1 (XDAC) | Log-likelihood 77.1, Fast-DetectGPT 71.8, Binoculars 62.3 | XDAC 98.5 |
| Human Kazakh text cut to 50 words, share flagged as AI (a preprint) | English-trained Desklib: 82.0% | Fine-tuned mDeBERTa: 24.4% |

So we expect AUROC around 0.6 to 0.8 from the zero-shot and ready-made detectors, and many false alarms from the English-trained one. On the Chinese part of MultiSocial our two readings of the same table disagree (Binoculars 0.64 or 0.74, Fast-DetectGPT 0.70 or 0.74): check the paper before quoting those.

## Tools we leave out

| Tool | Reason |
|---|---|
| Originality.ai | Its terms forbid publishing benchmark results without written consent; API only on a plan of 179 dollars a month |
| Copyleaks, Winston AI, ZeroGPT | Minimum lengths (255 characters; 300 characters; 150–200 words recommended) shut out most posts; Winston AI has no Korean |
| GPTZero | Supports Chinese and Korean since October 2025, but the API price is shown only after sign-up, and the website terms forbid automated use. Add it only if the entry price fits |
| DetectGPT, NPR | About 50 rewrites of every text; too slow |
| DNA-GPT | Tested only on texts of 1,000–2,000 characters |
| RADAR, SuperAnnotate and other English-only classifiers | Add little beyond Desklib |
| A detector fine-tuned by MULTITuDE or MultiSocial | No public weights; their data is request-only |
