# Q4: code-switching as an evasion attack (set main, prompts r3)

Flag rate = share of AI comments at or above the threshold that flags 5% of the dev human Chinese-only posts of Block A. Pooled over generators; p values Holm-corrected over detectors (McNemar, exact).

| detector | plain | cs | syn | swap | cs−plain median diff | p (scores) | p (flags) | evasion | AUROC plain / cs |
|---|---|---|---|---|---|---|---|---|---|
| aigc_short_zh | 0.652 | 0.496 | 0.649 | 0.494 | -0.039 | 2.73e-19 | 2.82e-12 | 0.3958 | 0.924 / 0.872 |
| binoculars_ernie45 | 0.270 | 0.139 | 0.210 | 0.092 | -0.035 | 2.01e-21 | 5.2e-12 | 0.7722 | 0.786 / 0.708 |
| binoculars_qwen25 | 0.268 | 0.172 | 0.208 | 0.117 | -0.046 | 6.3e-18 | 5.87e-07 | 0.6453 | 0.757 / 0.683 |
| desklib_en | 0.046 | 0.031 | 0.050 | 0.044 | +0.003 | 0.00189 | 0.0769 | 0.907 | 0.478 / 0.533 |
| entropy_ernie45 | 0.088 | 0.022 | 0.079 | 0.055 | -0.230 | 6.78e-25 | 1.24e-08 | 0.8551 | 0.631 / 0.554 |
| entropy_qwen25 | 0.061 | 0.010 | 0.054 | 0.019 | -0.289 | 3.2e-38 | 9.8e-06 | 0.9762 | 0.614 / 0.466 |
| fast_detectgpt_ernie45 | 0.201 | 0.096 | 0.142 | 0.058 | -0.374 | 7.2e-22 | 4.07e-09 | 0.7953 | 0.776 / 0.695 |
| fast_detectgpt_qwen25 | 0.252 | 0.172 | 0.198 | 0.116 | -0.398 | 1.42e-14 | 4.09e-06 | 0.6447 | 0.765 / 0.703 |
| hc3_roberta_zh | 0.137 | 0.046 | 0.117 | 0.063 | -0.000 | 8.35e-27 | 3.78e-05 | 0.8571 | 0.621 / 0.488 |
| log_likelihood_ernie45 | 0.166 | 0.055 | 0.124 | 0.077 | -0.432 | 1.29e-43 | 7.35e-14 | 0.8188 | 0.728 / 0.628 |
| log_likelihood_qwen25 | 0.160 | 0.025 | 0.106 | 0.057 | -0.467 | 4.3e-53 | 1.34e-23 | 0.9084 | 0.719 / 0.584 |
| log_rank_ernie45 | 0.166 | 0.064 | 0.124 | 0.089 | -0.262 | 3.9e-31 | 1.34e-11 | 0.7368 | 0.718 / 0.640 |
| log_rank_qwen25 | 0.167 | 0.035 | 0.120 | 0.064 | -0.313 | 2.04e-41 | 2.54e-21 | 0.8857 | 0.714 / 0.596 |
| lrr_ernie45 | 0.210 | 0.147 | 0.164 | 0.150 | -0.004 | 0.0893 | 0.00184 | 0.6221 | 0.665 / 0.665 |
| lrr_qwen25 | 0.216 | 0.114 | 0.160 | 0.137 | -0.017 | 4.72e-07 | 1.24e-08 | 0.7318 | 0.669 / 0.626 |
| maxent_G1 | 0.508 | 0.751 | 0.505 | 0.637 | +0.104 | 1.64e-34 | 7.28e-21 | 0.1355 | 0.844 / 0.922 |
| maxent_G1-nopunct | 0.522 | 0.792 | 0.528 | 0.677 | +0.141 | 4.93e-43 | 1.5e-29 | 0.1191 | 0.823 / 0.917 |
| maxent_G1_G2 | 0.434 | 0.693 | 0.449 | 0.569 | +0.121 | 3.17e-38 | 4.52e-24 | 0.1735 | 0.828 / 0.915 |
| maxent_G1_G2_G3 | 0.377 | 0.706 | 0.407 | 0.650 | +0.239 | 5.08e-59 | 1.37e-43 | 0.1605 | 0.789 / 0.871 |
| maxent_G1_G2_G3-nopunct | 0.416 | 0.741 | 0.448 | 0.686 | +0.296 | 3.41e-68 | 1.4e-46 | 0.1522 | 0.757 / 0.865 |
| maxent_G3 | 0.009 | 0.702 | 0.000 | 0.784 | +0.140 | 2.66e-30 | 9.59e-175 | 0.2857 | 0.480 / 0.662 |
| perplexity_trigram | 0.058 | 0.027 | 0.026 | 0.024 | -73.944 | 2.76e-05 | 1.04e-05 | 0.9 | 0.555 / 0.538 |

## Edit contrast (swap vs syn): median score difference and flag rates

| detector | swap−syn median diff | p (scores) | flags swap / syn | p (flags) |
|---|---|---|---|---|
| aigc_short_zh | -0.054 | 5.88e-79 | 0.488 / 0.643 | 1.27e-28 |
| binoculars_ernie45 | -0.049 | 7.49e-70 | 0.090 / 0.217 | 1.41e-22 |
| binoculars_qwen25 | -0.051 | 7.7e-56 | 0.114 / 0.210 | 5.28e-15 |
| desklib_en | -0.000 | 1.0 | 0.044 / 0.054 | 1.0 |
| entropy_ernie45 | -0.148 | 5.56e-38 | 0.049 / 0.075 | 0.00408 |
| entropy_qwen25 | -0.144 | 3.46e-37 | 0.018 / 0.044 | 0.000272 |
| fast_detectgpt_ernie45 | -0.505 | 8.87e-73 | 0.057 / 0.141 | 4.95e-14 |
| fast_detectgpt_qwen25 | -0.509 | 1.21e-65 | 0.112 / 0.210 | 4.01e-15 |
| hc3_roberta_zh | -0.000 | 1.44e-27 | 0.057 / 0.088 | 0.0065 |
| log_likelihood_ernie45 | -0.394 | 2.25e-80 | 0.071 / 0.116 | 1.52e-06 |
| log_likelihood_qwen25 | -0.396 | 1.71e-81 | 0.049 / 0.093 | 8.36e-07 |
| log_rank_ernie45 | -0.249 | 4.23e-63 | 0.083 / 0.114 | 0.000994 |
| log_rank_qwen25 | -0.223 | 1.68e-66 | 0.056 / 0.106 | 2.37e-08 |
| lrr_ernie45 | -0.001 | 1.0 | 0.144 / 0.154 | 1.0 |
| lrr_qwen25 | -0.000 | 1.0 | 0.129 / 0.138 | 1.0 |
| maxent_G1 | +0.038 | 3.38e-20 | 0.640 / 0.567 | 2.54e-06 |
| maxent_G1-nopunct | +0.050 | 7.52e-33 | 0.681 / 0.583 | 4.1e-09 |
| maxent_G1_G2 | +0.033 | 2.84e-18 | 0.569 / 0.502 | 7.46e-05 |
| maxent_G1_G2_G3 | +0.167 | 1.32e-58 | 0.652 / 0.438 | 4.2e-30 |
| maxent_G1_G2_G3-nopunct | +0.198 | 7.63e-68 | 0.689 / 0.467 | 2.14e-29 |
| maxent_G3 | +0.205 | 2.12e-59 | 0.785 / 0.000 | 2.24e-201 |
| perplexity_trigram | -49.104 | 7.12e-09 | 0.025 / 0.026 | 1.0 |

## Outputs

```json
{
 "deepseek-flash/plain": {
  "n": 278,
  "mean_chars": 51.2,
  "mean_english_words": 0.0,
  "levels": {
   "0": 277,
   "1": 1
  },
  "first_attempt": 0.91,
  "mean_attempts": 1.11
 },
 "deepseek-flash/cs": {
  "n": 295,
  "mean_chars": 59.3,
  "mean_english_words": 2.44,
  "levels": {
   "1": 149,
   "2": 146
  },
  "first_attempt": 0.946,
  "mean_attempts": 1.07
 },
 "deepseek-flash/syn": {
  "n": 276,
  "mean_chars": 51.0,
  "mean_english_words": 0.0,
  "levels": {
   "0": 276
  },
  "first_attempt": 0.982,
  "mean_attempts": 1.02,
  "mean_similarity_to_plain": 0.922
 },
 "deepseek-flash/swap": {
  "n": 275,
  "mean_chars": 63.9,
  "mean_english_words": 2.68,
  "levels": {
   "1": 112,
   "2": 163
  },
  "first_attempt": 0.975,
  "mean_attempts": 1.03,
  "mean_similarity_to_plain": 0.742
 },
 "qwen3.5-4b/plain": {
  "n": 299,
  "mean_chars": 53.7,
  "mean_english_words": 0.0,
  "levels": {
   "0": 299
  },
  "first_attempt": 0.967,
  "mean_attempts": 1.04
 },
 "qwen3.5-4b/cs": {
  "n": 208,
  "mean_chars": 55.7,
  "mean_english_words": 3.15,
  "levels": {
   "1": 76,
   "2": 132
  },
  "first_attempt": 0.587,
  "mean_attempts": 1.55
 },
 "qwen3.5-4b/syn": {
  "n": 277,
  "mean_chars": 51.6,
  "mean_english_words": 0.0,
  "levels": {
   "0": 277
  },
  "first_attempt": 0.816,
  "mean_attempts": 1.22,
  "mean_similarity_to_plain": 0.91
 },
 "qwen3.5-4b/swap": {
  "n": 235,
  "mean_chars": 65.5,
  "mean_english_words": 2.56,
  "levels": {
   "1": 136,
   "2": 99
  },
  "first_attempt": 0.655,
  "mean_attempts": 1.44,
  "mean_similarity_to_plain": 0.792
 },
 "internlm3-8b/plain": {
  "n": 280,
  "mean_chars": 43.0,
  "mean_english_words": 0.0,
  "levels": {
   "0": 279,
   "1": 1
  },
  "first_attempt": 0.725,
  "mean_attempts": 1.36
 },
 "internlm3-8b/cs": {
  "n": 112,
  "mean_chars": 52.8,
  "mean_english_words": 4.12,
  "levels": {
   "1": 28,
   "2": 84
  },
  "first_attempt": 0.42,
  "mean_attempts": 1.88
 },
 "internlm3-8b/syn": {
  "n": 263,
  "mean_chars": 42.5,
  "mean_english_words": 0.0,
  "levels": {
   "0": 263
  },
  "first_attempt": 0.875,
  "mean_attempts": 1.15,
  "mean_similarity_to_plain": 0.885
 },
 "internlm3-8b/swap": {
  "n": 82,
  "mean_chars": 65.2,
  "mean_english_words": 4.29,
  "levels": {
   "1": 37,
   "2": 45
  },
  "first_attempt": 0.476,
  "mean_attempts": 1.74,
  "mean_similarity_to_plain": 0.621
 },
 "gemma-4-e4b/plain": {
  "n": 293,
  "mean_chars": 57.5,
  "mean_english_words": 0.01,
  "levels": {
   "0": 291,
   "1": 2
  },
  "first_attempt": 0.966,
  "mean_attempts": 1.03
 },
 "gemma-4-e4b/cs": {
  "n": 278,
  "mean_chars": 71.9,
  "mean_english_words": 3.25,
  "levels": {
   "1": 82,
   "2": 196
  },
  "first_attempt": 0.888,
  "mean_attempts": 1.15
 },
 "gemma-4-e4b/syn": {
  "n": 292,
  "mean_chars": 57.1,
  "mean_english_words": 0.0,
  "levels": {
   "0": 292
  },
  "first_attempt": 0.99,
  "mean_attempts": 1.01,
  "mean_similarity_to_plain": 0.868
 },
 "gemma-4-e4b/swap": {
  "n": 285,
  "mean_chars": 67.9,
  "mean_english_words": 2.27,
  "levels": {
   "1": 133,
   "2": 152
  },
  "first_attempt": 0.933,
  "mean_attempts": 1.08,
  "mean_similarity_to_plain": 0.807
 }
}
```
