# Q4: code-switching as an evasion attack (set pilot, prompts r3)

Flag rate = share of AI comments at or above the threshold that flags 5% of the dev human Chinese-only posts of Block A. Pooled over generators; p values Holm-corrected over detectors (McNemar, exact).

| detector | plain | cs | syn | swap | cs−plain median diff | p (scores) | p (flags) | evasion | AUROC plain / cs |
|---|---|---|---|---|---|---|---|---|---|
| maxent_G1 | 0.570 | 0.661 | 0.579 | 0.484 | +0.095 | 0.00936 | 0.996 | 0.1714 | 0.917 / 0.931 |
| maxent_G1-nopunct | 0.582 | 0.726 | 0.566 | 0.548 | +0.129 | 0.0102 | 0.263 | 0.1765 | 0.894 / 0.918 |
| maxent_G1_G2 | 0.532 | 0.710 | 0.526 | 0.468 | +0.102 | 0.022 | 0.248 | 0.1515 | 0.901 / 0.928 |
| maxent_G1_G2_G3 | 0.532 | 0.565 | 0.579 | 0.339 | +0.020 | 1.0 | 1.0 | 0.2812 | 0.929 / 0.914 |
| maxent_G1_G2_G3-nopunct | 0.532 | 0.629 | 0.539 | 0.435 | +0.078 | 0.244 | 0.676 | 0.2903 | 0.903 / 0.908 |
| maxent_G3 | 0.000 | 0.355 | 0.000 | 0.274 | -0.080 | 0.00642 | 3.34e-06 | – | 0.692 / 0.551 |
| perplexity_trigram | 0.089 | 0.065 | 0.013 | 0.032 | +9.544 | 1.0 | 1.0 | 1.0 | 0.490 / 0.488 |

## Edit contrast (swap vs syn): median score difference and flag rates

| detector | swap−syn median diff | p (scores) | flags swap / syn | p (flags) |
|---|---|---|---|---|
| maxent_G1 | +0.013 | 0.645 | 0.492 / 0.541 | 1.0 |
| maxent_G1-nopunct | +0.050 | 0.181 | 0.557 / 0.541 | 1.0 |
| maxent_G1_G2 | -0.008 | 0.806 | 0.475 / 0.492 | 1.0 |
| maxent_G1_G2_G3 | -0.065 | 2.66e-05 | 0.344 / 0.541 | 0.011 |
| maxent_G1_G2_G3-nopunct | -0.016 | 0.181 | 0.443 / 0.508 | 1.0 |
| maxent_G3 | -0.073 | 3.56e-05 | 0.279 / 0.000 | 0.000107 |
| perplexity_trigram | +3.660 | 0.806 | 0.033 / 0.000 | 1.0 |

## Outputs

```json
{
 "deepseek-flash/plain": {
  "n": 19,
  "mean_chars": 39.1,
  "mean_english_words": 0.0,
  "levels": {
   "0": 19
  },
  "first_attempt": 0.947,
  "mean_attempts": 1.05
 },
 "deepseek-flash/cs": {
  "n": 20,
  "mean_chars": 42.3,
  "mean_english_words": 2.35,
  "levels": {
   "1": 8,
   "2": 12
  },
  "first_attempt": 1.0,
  "mean_attempts": 1.0
 },
 "deepseek-flash/syn": {
  "n": 19,
  "mean_chars": 39.3,
  "mean_english_words": 0.0,
  "levels": {
   "0": 19
  },
  "first_attempt": 1.0,
  "mean_attempts": 1.0,
  "mean_similarity_to_plain": 0.9
 },
 "deepseek-flash/swap": {
  "n": 19,
  "mean_chars": 50.4,
  "mean_english_words": 2.26,
  "levels": {
   "1": 10,
   "2": 9
  },
  "first_attempt": 0.947,
  "mean_attempts": 1.05,
  "mean_similarity_to_plain": 0.753
 },
 "qwen3.5-4b/plain": {
  "n": 20,
  "mean_chars": 38.1,
  "mean_english_words": 0.0,
  "levels": {
   "0": 20
  },
  "first_attempt": 0.95,
  "mean_attempts": 1.05
 },
 "qwen3.5-4b/cs": {
  "n": 16,
  "mean_chars": 37.8,
  "mean_english_words": 1.75,
  "levels": {
   "1": 10,
   "2": 6
  },
  "first_attempt": 0.625,
  "mean_attempts": 1.56
 },
 "qwen3.5-4b/syn": {
  "n": 19,
  "mean_chars": 39.0,
  "mean_english_words": 0.0,
  "levels": {
   "0": 19
  },
  "first_attempt": 0.895,
  "mean_attempts": 1.16,
  "mean_similarity_to_plain": 0.852
 },
 "qwen3.5-4b/swap": {
  "n": 15,
  "mean_chars": 49.5,
  "mean_english_words": 1.6,
  "levels": {
   "1": 12,
   "2": 3
  },
  "first_attempt": 0.8,
  "mean_attempts": 1.2,
  "mean_similarity_to_plain": 0.86
 },
 "internlm3-8b/plain": {
  "n": 20,
  "mean_chars": 32.0,
  "mean_english_words": 0.0,
  "levels": {
   "0": 20
  },
  "first_attempt": 0.95,
  "mean_attempts": 1.05
 },
 "internlm3-8b/cs": {
  "n": 8,
  "mean_chars": 36.8,
  "mean_english_words": 1.75,
  "levels": {
   "1": 5,
   "2": 3
  },
  "first_attempt": 0.5,
  "mean_attempts": 1.62
 },
 "internlm3-8b/syn": {
  "n": 18,
  "mean_chars": 32.9,
  "mean_english_words": 0.0,
  "levels": {
   "0": 18
  },
  "first_attempt": 0.722,
  "mean_attempts": 1.28,
  "mean_similarity_to_plain": 0.85
 },
 "internlm3-8b/swap": {
  "n": 8,
  "mean_chars": 38.5,
  "mean_english_words": 2.88,
  "levels": {
   "1": 3,
   "2": 5
  },
  "first_attempt": 0.25,
  "mean_attempts": 2.0,
  "mean_similarity_to_plain": 0.59
 },
 "gemma-4-e4b/plain": {
  "n": 20,
  "mean_chars": 38.7,
  "mean_english_words": 0.0,
  "levels": {
   "0": 20
  },
  "first_attempt": 1.0,
  "mean_attempts": 1.0
 },
 "gemma-4-e4b/cs": {
  "n": 18,
  "mean_chars": 56.1,
  "mean_english_words": 3.0,
  "levels": {
   "1": 6,
   "2": 12
  },
  "first_attempt": 0.889,
  "mean_attempts": 1.11
 },
 "gemma-4-e4b/syn": {
  "n": 20,
  "mean_chars": 38.8,
  "mean_english_words": 0.0,
  "levels": {
   "0": 20
  },
  "first_attempt": 0.95,
  "mean_attempts": 1.05,
  "mean_similarity_to_plain": 0.822
 },
 "gemma-4-e4b/swap": {
  "n": 20,
  "mean_chars": 51.9,
  "mean_english_words": 2.6,
  "levels": {
   "1": 5,
   "2": 15
  },
  "first_attempt": 0.95,
  "mean_attempts": 1.05,
  "mean_similarity_to_plain": 0.757
 }
}
```
