# Q4 defense: translating the English words back into Chinese before scoring

Translator deepseek-flash, prompt t1. Rates at the threshold that flags 5% of the dev human Chinese-only posts. Human: the dev human code-switched posts of Block A.

Translated / asked: {"cs": [892, 893], "human_cs": [296, 300], "plain": [4, 4], "swap": [876, 877]}

| detector | human cs: original → back | AI cs: original → back | AI plain (same pairs) | AI swap: original → back |
|---|---|---|---|---|
| aigc_short_zh | 0.034 → 0.041 | 0.497 → 0.660 | 0.657 | 0.493 → 0.639 |
| binoculars_ernie45 | 0.017 → 0.030 | 0.139 → 0.291 | 0.276 | 0.092 → 0.269 |
| binoculars_qwen25 | 0.007 → 0.024 | 0.173 → 0.286 | 0.272 | 0.118 → 0.261 |
| desklib_en | 0.037 → 0.051 | 0.030 → 0.043 | 0.049 | 0.045 → 0.046 |
| entropy_ernie45 | 0.007 → 0.017 | 0.022 → 0.030 | 0.080 | 0.055 → 0.076 |
| entropy_qwen25 | 0.014 → 0.017 | 0.010 → 0.015 | 0.049 | 0.019 → 0.049 |
| fast_detectgpt_ernie45 | 0.017 → 0.024 | 0.096 → 0.195 | 0.199 | 0.058 → 0.180 |
| fast_detectgpt_qwen25 | 0.003 → 0.030 | 0.173 → 0.280 | 0.265 | 0.116 → 0.250 |
| hc3_roberta_zh | 0.044 → 0.030 | 0.046 → 0.038 | 0.098 | 0.063 → 0.094 |
| log_likelihood_ernie45 | 0.007 → 0.010 | 0.055 → 0.099 | 0.160 | 0.078 → 0.147 |
| log_likelihood_qwen25 | 0.007 → 0.014 | 0.025 → 0.062 | 0.152 | 0.057 → 0.135 |
| log_rank_ernie45 | 0.003 → 0.014 | 0.064 → 0.101 | 0.155 | 0.089 → 0.146 |
| log_rank_qwen25 | 0.000 → 0.007 | 0.035 → 0.077 | 0.163 | 0.064 → 0.147 |
| lrr_ernie45 | 0.014 → 0.024 | 0.147 → 0.159 | 0.200 | 0.151 → 0.201 |
| lrr_qwen25 | 0.014 → 0.024 | 0.114 → 0.150 | 0.208 | 0.137 → 0.175 |
| maxent_G1 | 0.095 → 0.101 | 0.751 → 0.734 | 0.565 | 0.638 → 0.575 |
| maxent_G1-nopunct | 0.155 → 0.135 | 0.791 → 0.731 | 0.565 | 0.678 → 0.589 |
| maxent_G1_G2 | 0.071 → 0.071 | 0.693 → 0.647 | 0.481 | 0.570 → 0.492 |
| maxent_G1_G2_G3 | 0.145 → 0.074 | 0.705 → 0.564 | 0.406 | 0.651 → 0.412 |
| maxent_G1_G2_G3-nopunct | 0.230 → 0.145 | 0.741 → 0.585 | 0.428 | 0.687 → 0.450 |
| maxent_G3 | 0.547 → 0.010 | 0.702 → 0.007 | 0.008 | 0.785 → 0.001 |
| perplexity_trigram | 0.037 → 0.051 | 0.027 → 0.089 | 0.070 | 0.024 → 0.062 |
