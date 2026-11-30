# v2: a detector trained on many platforms and many models

Written on 30 November 2026, after the data were built and while the new AI texts were being generated, **before any v2 detector was trained**. It fixes the data, the variants, the rule that chooses among them and what the one test run reports. Configuration: `configs/v2.json`.

## Why

The run-2 detector was trained mostly on DeepSeek-V4.1-Flash posts and Weibo posts. On Xiaohongshu notes by other model families it caught about half of the AI notes at its threshold. v2 trains one detector on a balanced mix of platforms and model families and tests it on platforms, models and genres it never saw.

## Data (`scripts/v2_build.py`, `scripts/v2_generate.py`, `scripts/v2_cred.py`)

- **Groups.** A group is one human post (or RedNote note) and every AI text written from it, or one RedNote AI note. Groups never cross splits.
- **In-domain platforms, split 60/20/20 by group** within each platform and stratum (the human text's condition, or the AI note's family): Weibo (Block A and the simplifyweibo pool), Reddit r/China_irl (Block A), Xiaohongshu (RedNote-Vibe; its Claude notes are left out) and Weibo replies (LCCC; Chinese-only on both sides). The 10,223 extra human code-switched Weibo posts are training only.
- **The test fifth comes only from groups that no earlier run evaluated**: the training splits and pools of runs 1 and 2. Texts that runs 1 and 2 evaluated only train or tune v2 (`summary.json` checks: 0 such test groups).
- **Test-only sets:** Douban reviews (the run-2 review pool, never evaluated: 3,000 human and 2,978 DeepSeek reviews, plus the new reviews below) as an unseen platform; Block B's forum sentences as an unseen genre (run 2 evaluated them, so they are reported as a second use); Q4's comments and the humanized rewrites as attacks (also a second use); and C-ReD (5 domains, 9 LLMs; never used before) as an external benchmark.
- **New AI texts, through OpenRouter:** twelve everyday models write for sampled groups of every platform with the study's prompts and checks (`scripts/v2_generate.py`): posts (v1 write prompt on 微博, Reddit 的中文社区, 小红书, from a one-sentence description), Weibo replies (Q4's plain comment prompt) and Douban reviews (run 2's review prompt). Ten models are training families (DeepSeek, Qwen, GLM, Kimi, MiniMax, Hunyuan, GPT, Gemini, Llama, Mistral); **Claude (Haiku 5.5) and Seed (Doubao 2.0 Mini) are held out**: they write only for test groups, and C-ReD's Claude and Doubao texts are also unseen families.
- **Supplement (added the same day, still before any training; `plan_supplement.jsonl`):** training-only DeepSeek texts for Xiaohongshu and LCCC groups, so that the deepseek-only variant can match the balanced variant's AI count in every cell; and 900 more LCCC groups answered by two of the other nine training models each, because the length check (at least 15 characters) rejects many short replies. A text still missing after three attempts gets up to eight (the first three are cached and reused).

## Variants (`scripts/v2_lab.py`)

All fine-tune the released AIGC short detector as in run 2 (3 epochs, AdamW, learning rate 2e-5, 160 tokens, batch 16) on the training split. The training texts come in cells, one per platform and condition (code-switched or Chinese-only); every cell holds as many AI as human texts, so that neither the platform nor the condition tells the label. A platform has at most 4,000 texts of each label, the code-switched cell at most half of them, and every cell is as large as every variant can fill.

1. **balanced**: in every cell the AI texts are spread as evenly as possible over the training families, no family above a quarter of the cell (with the final data: 23,226 training texts, DeepSeek 13% of the AI side; `results/v2/data.md`).
2. **deepseek-only**: the same human texts and, in every cell, the same number of AI texts, all by DeepSeek models: isolates what diversity on the AI side buys.
3. **balanced + label smoothing (0.1)**: the balanced texts, against the overconfidence found in run 2.

A variant's score for a text is its logit margin (AI minus human), so that confident texts do not tie at a probability of 1.

**The course-method detector** (added the same evening, still before any training): our maximum-entropy classifier of run 2 (`scripts/our_detector.py`: our numpy logistic regression on character n-grams, G1; the surprisals of our trigram language model, G2; and code-switching features, G3), trained on the balanced variant's texts, with its L2 strength chosen by the mean family AUROC on dev. Its ablation (G1, G1+G2, G3) and three shortcut probes (length, format, share of English alone; dev only, an AUROC above 0.6 is an alarm) run beside it. The language model is run 1's (trained on Weibo and Reddit posts outside every block); of all v2 texts only seven very short forum phrases (such as 你好, 支持一下) also occur in its training posts. The maxent detectors are compared with the variants, not chosen among them.

## The rule that chooses (dev only)

- **Threshold:** the score that flags 5% of the dev human texts, with each in-domain platform weighted equally.
- **Conditions:** at that threshold, every platform's human false-positive rate at most 8%, and the code-switched and Chinese-only human false-positive rates (all platforms) within 3 points of each other.
- **Choice:** among the variants that meet them, the highest mean AUROC over the AI families of the dev split (each family's AI texts against all dev human texts). A difference under 0.005 goes to the simpler variant (balanced, then label smoothing, then deepseek-only). If no variant meets the conditions, the same rule chooses among all three, and the report says so.

The choice is recorded in `results/v2/choice.json` before the test run.

## The one test run

Every variant is scored once on every test set, after the choice is recorded; nothing is changed afterwards. So are the maxent detectors and four released detectors, with thresholds set on the v2 dev split by the same rule: the AIGC short detector without fine-tuning (every variant's starting point), the HC3 Chinese RoBERTa detector, and Fast-DetectGPT and Binoculars with Qwen2.5-1.5B (and its Instruct model). Reported, at the dev threshold:

- in-domain test: AUROC and recall per platform and per family, seen and held-out (Claude, Seed) families apart; human false-positive rate per platform and for code-switched against Chinese-only posts;
- Douban (unseen platform), the forum sentences (unseen genre), C-ReD (external; by domain and generator; long texts are read up to 160 tokens);
- Q2 on the forum sentences, the same content with and without English: a student's code-switched sentence against its Chinese translation, and an AI sentence against its Chinese-only rewrite (share of pairs where the code-switched version scores lower, Wilcoxon signed-rank test; flagged shares, McNemar's test);
- the attacks: the share of Q4's comments (all four conditions) and of the rewrites flagged.
