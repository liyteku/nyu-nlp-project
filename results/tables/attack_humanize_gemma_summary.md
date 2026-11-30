# A second attack: comments rewritten to read as if a person typed them

Rewriter gemma-4-e4b, prompt h1; each rewrite against its own plain comment, flag rates at the threshold that flags 5% of the dev human Chinese-only posts.

Rewritten / plain comments: {"deepseek-flash": [271, 278], "qwen3.5-4b": [292, 299], "internlm3-8b": [247, 280], "gemma-4-e4b": [284, 293]}

| detector | all: plain → rewritten | p (Holm) | DeepSeek's: plain → rewritten |
|---|---|---|---|
| aigc_short_zh | 0.663 → 0.420 | 1.77e-47 | 0.531 → 0.351 |
| binoculars_ernie45 | 0.274 → 0.164 | 6.85e-12 | 0.144 → 0.111 |
| binoculars_qwen25 | 0.273 → 0.167 | 4.61e-12 | 0.096 → 0.070 |
| desklib_en | 0.048 → 0.059 | 0.492 | 0.118 → 0.074 |
| entropy_ernie45 | 0.090 → 0.026 | 2.26e-12 | 0.018 → 0.007 |
| entropy_qwen25 | 0.060 → 0.004 | 7.05e-17 | 0.030 → 0.004 |
| fast_detectgpt_ernie45 | 0.206 → 0.108 | 4.02e-12 | 0.103 → 0.085 |
| fast_detectgpt_qwen25 | 0.261 → 0.180 | 7.24e-08 | 0.103 → 0.092 |
| hc3_roberta_zh | 0.133 → 0.005 | 8.72e-40 | 0.022 → 0.004 |
| log_likelihood_ernie45 | 0.171 → 0.052 | 4e-25 | 0.048 → 0.011 |
| log_likelihood_qwen25 | 0.163 → 0.036 | 1.35e-30 | 0.037 → 0.011 |
| log_rank_ernie45 | 0.171 → 0.051 | 1.38e-26 | 0.041 → 0.022 |
| log_rank_qwen25 | 0.171 → 0.037 | 2.75e-34 | 0.041 → 0.011 |
| lrr_ernie45 | 0.214 → 0.114 | 3.4e-15 | 0.070 → 0.059 |
| lrr_qwen25 | 0.218 → 0.096 | 4.41e-20 | 0.055 → 0.059 |
| maxent_G1 | 0.517 → 0.777 | 1.06e-49 | 0.764 → 0.845 |
| maxent_G1-nopunct | 0.528 → 0.826 | 5.83e-64 | 0.727 → 0.849 |
| maxent_G1_G2 | 0.441 → 0.694 | 1.09e-43 | 0.690 → 0.753 |
| maxent_G1_G2_G3 | 0.378 → 0.589 | 1.68e-30 | 0.605 → 0.661 |
| maxent_G1_G2_G3-nopunct | 0.410 → 0.672 | 6.95e-45 | 0.594 → 0.686 |
| maxent_G3 | 0.005 → 0.000 | 0.0936 | 0.004 → 0.000 |
| perplexity_trigram | 0.060 → 0.053 | 0.492 | 0.022 → 0.026 |
