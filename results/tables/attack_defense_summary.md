# Q4 defense: zero-shot scores without the Latin-letter tokens (set main)

Threshold: 5% of the dev human Chinese-only posts (the same in every variant, as those posts have no Latin letter). FPR on the dev human code-switched posts; flag rates of the AI comments.

| detector | variant | FPR human cs | plain | cs | syn | swap | cs−plain flags p (Holm) |
|---|---|---|---|---|---|---|---|
| log_likelihood_qwen25 | all | 0.007 | 0.160 | 0.025 | 0.106 | 0.057 | 9.46e-24 |
| log_likelihood_qwen25 | non_latin | 0.027 | 0.160 | 0.085 | 0.106 | 0.139 | 2.11e-05 |
| log_likelihood_qwen25 | non_latin_or_after | 0.037 | 0.160 | 0.085 | 0.106 | 0.152 | 1.74e-05 |
| log_rank_qwen25 | all | 0.000 | 0.168 | 0.035 | 0.120 | 0.064 | 9.78e-22 |
| log_rank_qwen25 | non_latin | 0.023 | 0.168 | 0.118 | 0.120 | 0.150 | 0.0233 |
| log_rank_qwen25 | non_latin_or_after | 0.040 | 0.168 | 0.109 | 0.120 | 0.154 | 0.00195 |
| entropy_qwen25 | all | 0.013 | 0.061 | 0.010 | 0.054 | 0.019 | 3.92e-06 |
| entropy_qwen25 | non_latin | 0.013 | 0.061 | 0.010 | 0.054 | 0.024 | 1.37e-05 |
| entropy_qwen25 | non_latin_or_after | 0.017 | 0.061 | 0.013 | 0.054 | 0.025 | 0.000215 |
| lrr_qwen25 | all | 0.017 | 0.216 | 0.114 | 0.160 | 0.137 | 8.28e-09 |
| lrr_qwen25 | non_latin | 0.053 | 0.216 | 0.192 | 0.160 | 0.181 | 1.0 |
| lrr_qwen25 | non_latin_or_after | 0.060 | 0.216 | 0.182 | 0.160 | 0.200 | 0.5 |
| fast_detectgpt_qwen25 | all | 0.003 | 0.252 | 0.172 | 0.198 | 0.116 | 2.04e-06 |
| fast_detectgpt_qwen25 | non_latin | 0.050 | 0.252 | 0.398 | 0.198 | 0.316 | 1.14e-12 |
| fast_detectgpt_qwen25 | non_latin_or_after | 0.054 | 0.252 | 0.412 | 0.198 | 0.322 | 9.88e-15 |
| binoculars_qwen25 | all | 0.007 | 0.267 | 0.171 | 0.208 | 0.117 | 2.91e-07 |
| binoculars_qwen25 | non_latin | 0.057 | 0.268 | 0.408 | 0.208 | 0.330 | 5.63e-12 |
| binoculars_qwen25 | non_latin_or_after | 0.074 | 0.267 | 0.411 | 0.208 | 0.351 | 1.11e-12 |
| log_likelihood_ernie45 | all | 0.007 | 0.166 | 0.055 | 0.124 | 0.077 | 5.25e-14 |
| log_likelihood_ernie45 | non_latin | 0.017 | 0.166 | 0.124 | 0.124 | 0.139 | 0.0848 |
| log_likelihood_ernie45 | non_latin_or_after | 0.020 | 0.166 | 0.107 | 0.124 | 0.136 | 0.00179 |
| log_rank_ernie45 | all | 0.003 | 0.166 | 0.064 | 0.124 | 0.089 | 9.76e-12 |
| log_rank_ernie45 | non_latin | 0.020 | 0.166 | 0.123 | 0.124 | 0.138 | 0.163 |
| log_rank_ernie45 | non_latin_or_after | 0.020 | 0.167 | 0.112 | 0.124 | 0.135 | 0.0117 |
| entropy_ernie45 | all | 0.007 | 0.088 | 0.022 | 0.079 | 0.055 | 8.28e-09 |
| entropy_ernie45 | non_latin | 0.010 | 0.089 | 0.012 | 0.079 | 0.054 | 4.23e-12 |
| entropy_ernie45 | non_latin_or_after | 0.010 | 0.088 | 0.009 | 0.079 | 0.054 | 1.31e-13 |
| lrr_ernie45 | all | 0.013 | 0.210 | 0.148 | 0.164 | 0.150 | 0.00125 |
| lrr_ernie45 | non_latin | 0.037 | 0.210 | 0.196 | 0.164 | 0.179 | 1.0 |
| lrr_ernie45 | non_latin_or_after | 0.030 | 0.209 | 0.180 | 0.164 | 0.181 | 0.5 |
| fast_detectgpt_ernie45 | all | 0.017 | 0.201 | 0.096 | 0.142 | 0.058 | 2.85e-09 |
| fast_detectgpt_ernie45 | non_latin | 0.053 | 0.200 | 0.317 | 0.142 | 0.235 | 1.22e-09 |
| fast_detectgpt_ernie45 | non_latin_or_after | 0.057 | 0.199 | 0.314 | 0.142 | 0.230 | 6.08e-09 |
| binoculars_ernie45 | all | 0.017 | 0.267 | 0.139 | 0.208 | 0.092 | 9.63e-12 |
| binoculars_ernie45 | non_latin | 0.067 | 0.268 | 0.421 | 0.208 | 0.319 | 6.59e-12 |
| binoculars_ernie45 | non_latin_or_after | 0.077 | 0.268 | 0.422 | 0.208 | 0.326 | 5.62e-12 |

## Mean surprisal of tokens with and without a Latin letter

```json
{
 "qwen25": {
  "ai_plain": {
   "latin_tokens": 27,
   "other_tokens": 37486,
   "mean_surprisal_latin": 4.8195,
   "mean_surprisal_other": 4.187
  },
  "ai_cs": {
   "latin_tokens": 3586,
   "other_tokens": 25683,
   "mean_surprisal_latin": 7.3946,
   "mean_surprisal_other": 4.3172
  },
  "ai_syn": {
   "latin_tokens": 0,
   "other_tokens": 36112,
   "mean_surprisal_latin": null,
   "mean_surprisal_other": 4.3224
  },
  "ai_swap": {
   "latin_tokens": 3054,
   "other_tokens": 27102,
   "mean_surprisal_latin": 8.3535,
   "mean_surprisal_other": 4.249
  },
  "human_cs": {
   "latin_tokens": 940,
   "other_tokens": 8457,
   "mean_surprisal_latin": 7.952,
   "mean_surprisal_other": 5.0667
  },
  "human_mono": {
   "latin_tokens": 0,
   "other_tokens": 11916,
   "mean_surprisal_latin": null,
   "mean_surprisal_other": 4.6859
  }
 },
 "ernie45": {
  "ai_plain": {
   "latin_tokens": 28,
   "other_tokens": 37147,
   "mean_surprisal_latin": 5.6861,
   "mean_surprisal_other": 4.8708
  },
  "ai_cs": {
   "latin_tokens": 3646,
   "other_tokens": 25526,
   "mean_surprisal_latin": 7.8792,
   "mean_surprisal_other": 4.9495
  },
  "ai_syn": {
   "latin_tokens": 0,
   "other_tokens": 35918,
   "mean_surprisal_latin": null,
   "mean_surprisal_other": 4.9845
  },
  "ai_swap": {
   "latin_tokens": 3103,
   "other_tokens": 26925,
   "mean_surprisal_latin": 8.7397,
   "mean_surprisal_other": 4.9304
  },
  "human_cs": {
   "latin_tokens": 1019,
   "other_tokens": 8295,
   "mean_surprisal_latin": 8.4969,
   "mean_surprisal_other": 5.8421
  },
  "human_mono": {
   "latin_tokens": 0,
   "other_tokens": 11696,
   "mean_surprisal_latin": null,
   "mean_surprisal_other": 5.4617
  }
 }
}
```
