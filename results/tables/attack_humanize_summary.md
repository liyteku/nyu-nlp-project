# A second attack: comments rewritten to read as if a person typed them

Rewriter deepseek-flash, prompt h1; each rewrite against its own plain comment, flag rates at the threshold that flags 5% of the dev human Chinese-only posts.

Rewritten / plain comments: {"deepseek-flash": [274, 278], "qwen3.5-4b": [291, 299], "internlm3-8b": [245, 280], "gemma-4-e4b": [286, 293]}

| detector | all: plain → rewritten | p (Holm) | DeepSeek's: plain → rewritten |
|---|---|---|---|
| aigc_short_zh | 0.665 → 0.388 | 1.89e-61 | 0.536 → 0.307 |
| binoculars_ernie45 | 0.278 → 0.119 | 3e-29 | 0.150 → 0.088 |
| binoculars_qwen25 | 0.276 → 0.109 | 1.66e-35 | 0.095 → 0.033 |
| desklib_en | 0.047 → 0.078 | 0.0021 | 0.117 → 0.102 |
| entropy_ernie45 | 0.089 → 0.019 | 1.13e-16 | 0.022 → 0.007 |
| entropy_qwen25 | 0.060 → 0.015 | 3.06e-10 | 0.033 → 0.022 |
| fast_detectgpt_ernie45 | 0.207 → 0.075 | 2.87e-27 | 0.102 → 0.051 |
| fast_detectgpt_qwen25 | 0.261 → 0.109 | 5.11e-30 | 0.102 → 0.044 |
| hc3_roberta_zh | 0.137 → 0.001 | 4.2e-44 | 0.026 → 0.000 |
| log_likelihood_ernie45 | 0.172 → 0.028 | 5.52e-40 | 0.051 → 0.007 |
| log_likelihood_qwen25 | 0.164 → 0.024 | 1.25e-36 | 0.040 → 0.011 |
| log_rank_ernie45 | 0.173 → 0.027 | 1.86e-44 | 0.044 → 0.011 |
| log_rank_qwen25 | 0.173 → 0.023 | 3.95e-41 | 0.044 → 0.007 |
| lrr_ernie45 | 0.218 → 0.084 | 1.09e-27 | 0.073 → 0.033 |
| lrr_qwen25 | 0.221 → 0.066 | 1.09e-30 | 0.058 → 0.036 |
| maxent_G1 | 0.520 → 0.783 | 3.58e-54 | 0.759 → 0.788 |
| maxent_G1-nopunct | 0.533 → 0.831 | 9.09e-69 | 0.730 → 0.788 |
| maxent_G1_G2 | 0.443 → 0.737 | 1.22e-61 | 0.686 → 0.770 |
| maxent_G1_G2_G3 | 0.377 → 0.646 | 4.45e-52 | 0.602 → 0.719 |
| maxent_G1_G2_G3-nopunct | 0.406 → 0.707 | 1.39e-62 | 0.591 → 0.715 |
| maxent_G3 | 0.006 → 0.000 | 0.0156 | 0.007 → 0.000 |
| perplexity_trigram | 0.061 → 0.034 | 0.000405 | 0.022 → 0.033 |
