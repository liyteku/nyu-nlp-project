# v2 results

AUROC: 0.5 is chance, 1 is perfect. Rates in %, at each detector's dev threshold (flags 5% of dev human texts, platforms weighted equally). FPR: human texts flagged; recall: AI texts flagged.

## Dev (choice of the variant)

Chosen: **v2 balanced, more data + punctuation dropout** (eligible: balanced, balanced_ls, balanced_aug, balanced_large, balanced_large_aug, deepseek_only, ens_ft).

| detector | mean family AUROC | AUROC weibo | AUROC reddit | AUROC xhs | AUROC lccc | FPR weibo | FPR reddit | FPR xhs | FPR lccc | FPR cs | FPR mono | meets |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 balanced | 0.977 | 0.991 | 0.973 | 0.966 | 0.966 | 3.9 | 5.3 | 5.8 | 4.9 | 4.1 | 5.4 | yes |
| v2 balanced + label smoothing | 0.974 | 0.990 | 0.975 | 0.963 | 0.962 | 3.7 | 6.0 | 5.5 | 4.8 | 4.2 | 5.1 | yes |
| v2 DeepSeek only | 0.967 | 0.992 | 0.975 | 0.952 | 0.961 | 3.0 | 8.0 | 3.1 | 5.9 | 2.9 | 4.0 | yes |
| v2 balanced + punctuation dropout | 0.977 | 0.991 | 0.974 | 0.966 | 0.963 | 3.7 | 6.0 | 5.5 | 4.5 | 3.7 | 5.2 | yes |
| v2 balanced, more data | 0.972 | 0.986 | 0.972 | 0.964 | 0.963 | 4.3 | 4.0 | 6.9 | 4.8 | 4.2 | 6.1 | yes |
| v2 balanced, more data + punctuation dropout | 0.980 | 0.993 | 0.976 | 0.975 | 0.966 | 3.1 | 6.3 | 6.1 | 4.4 | 3.6 | 5.4 | yes |
| v2 ensemble of the six | 0.981 | 0.994 | 0.978 | 0.973 | 0.971 | 3.7 | 6.3 | 5.0 | 4.9 | 4.1 | 4.9 | yes |
| maxent: n-grams + trigram LM + code-switching | 0.944 | 0.983 | 0.956 | 0.903 | 0.928 | 4.0 | 5.3 | 4.4 | 6.2 | 2.5 | 5.2 | yes |
| maxent: n-grams only | 0.944 | 0.982 | 0.955 | 0.907 | 0.929 | 4.2 | 5.3 | 4.4 | 6.1 | 3.1 | 5.1 | yes |
| maxent: n-grams + trigram LM | 0.944 | 0.982 | 0.954 | 0.907 | 0.930 | 4.5 | 5.3 | 4.2 | 5.9 | 3.5 | 4.9 | yes |
| maxent: code-switching features only | 0.588 | 0.668 | 0.627 | 0.515 | 0.497 | 5.6 | 12.0 | 2.2 | 0.0 | 12.3 | 0.9 | no |
| AIGC detector (released) | 0.887 | 0.883 | 0.911 | 0.907 | 0.846 | 6.7 | 1.7 | 10.1 | 1.3 | 6.0 | 7.4 | no |
| HC3 RoBERTa (released) | 0.534 | 0.493 | 0.530 | 0.537 | 0.547 | 4.5 | 4.0 | 5.9 | 5.6 | 4.7 | 5.6 | yes |
| Fast-DetectGPT (Qwen2.5-1.5B) | 0.691 | 0.667 | 0.630 | 0.704 | 0.616 | 3.9 | 3.3 | 5.9 | 6.8 | 1.6 | 6.3 | no |
| Binoculars (Qwen2.5-1.5B) | 0.695 | 0.654 | 0.622 | 0.721 | 0.620 | 3.3 | 3.3 | 4.2 | 9.1 | 1.0 | 5.8 | no |

### Decisions at the threshold (dev)

Recall: AI texts caught when 5% of human texts are flagged (mean over families, and over all AI texts); at 1%: the same at a threshold that flags 1% of human texts. Balanced accuracy and F1 as if AI and human texts were equally many.

| detector | mean family recall | recall | recall at 1% FPR | balanced accuracy | F1 | worst family recall | worst platform AUROC |
|---|---|---|---|---|---|---|---|
| v2 balanced | 90.3 | 89.4 | 75.1 | 92.1 | 91.9 | 85.0 | 0.966 |
| v2 balanced + label smoothing | 89.6 | 89.3 | 64.4 | 92.2 | 92.0 | 84.0 | 0.962 |
| v2 DeepSeek only | 84.8 | 86.4 | 72.3 | 91.3 | 90.8 | 72.7 | 0.952 |
| v2 balanced + punctuation dropout | 89.6 | 89.1 | 75.1 | 92.1 | 91.9 | 84.3 | 0.963 |
| v2 balanced, more data | 90.5 | 90.5 | 51.2 | 92.4 | 92.2 | 84.0 | 0.963 |
| v2 balanced, more data + punctuation dropout | 90.7 | 90.8 | 74.8 | 92.9 | 92.7 | 85.0 | 0.966 |
| v2 ensemble of the six | 91.1 | 91.1 | 77.6 | 93.2 | 93.0 | 86.2 | 0.971 |
| maxent: n-grams + trigram LM + code-switching | 75.4 | 75.8 | 50.7 | 85.5 | 84.0 | 55.4 | 0.903 |
| maxent: n-grams only | 74.1 | 74.6 | 51.8 | 85.0 | 83.2 | 53.0 | 0.907 |
| maxent: n-grams + trigram LM | 74.7 | 75.2 | 51.3 | 85.3 | 83.6 | 53.5 | 0.907 |
| maxent: code-switching features only | 10.7 | 10.1 | 1.6 | 53.5 | 17.8 | 5.2 | 0.497 |
| AIGC detector (released) | 62.1 | 60.4 | 35.5 | 76.6 | 72.1 | 51.5 | 0.846 |
| HC3 RoBERTa (released) | 6.8 | 5.3 | 1.4 | 49.9 | 9.5 | 1.7 | 0.493 |
| Fast-DetectGPT (Qwen2.5-1.5B) | 22.6 | 18.4 | 6.6 | 56.5 | 29.6 | 8.6 | 0.616 |
| Binoculars (Qwen2.5-1.5B) | 23.4 | 18.6 | 4.0 | 56.8 | 30.1 | 8.3 | 0.620 |

### Without punctuation (dev)

The same dev texts with punctuation, symbols and spacing removed, scored at the threshold of the texts as they are: how much a detector leans on format.

| detector | AUROC | AUROC without punctuation | FPR | recall |
|---|---|---|---|---|
| v2 balanced | 0.976 | 0.964 | 2.9 | 77.8 |
| v2 balanced + label smoothing | 0.973 | 0.960 | 2.4 | 75.3 |
| v2 DeepSeek only | 0.970 | 0.950 | 3.1 | 75.6 |
| v2 balanced + punctuation dropout | 0.976 | 0.968 | 5.8 | 87.4 |
| v2 balanced, more data | 0.972 | 0.966 | 2.6 | 78.1 |
| v2 balanced, more data + punctuation dropout | 0.980 | 0.972 | 6.4 | 89.1 |
| v2 ensemble of the six | 0.982 | 0.972 | 3.2 | 83.0 |
| maxent: n-grams + trigram LM + code-switching | 0.942 | 0.928 | 3.0 | 62.9 |
| maxent: n-grams only | 0.944 | 0.928 | 3.0 | 62.5 |
| maxent: n-grams + trigram LM | 0.943 | 0.928 | 3.0 | 62.2 |
| maxent: code-switching features only | 0.581 | 0.580 | 3.0 | 9.7 |
| AIGC detector (released) | 0.882 | 0.864 | 4.1 | 45.5 |
| HC3 RoBERTa (released) | 0.507 | 0.482 | 2.0 | 1.8 |

### Shortcut probes (dev): can one surface feature tell the training texts apart?

A probe is the maxent classifier on a single surface feature; an AUROC above 0.6 would mean that the AI and human texts differ in that feature alone, which a detector could learn instead of the writing.

| probe | AUROC | AUROC weibo | AUROC reddit | AUROC xhs | AUROC lccc |  |
|---|---|---|---|---|---|---|
| probe: length only | 0.511 | 0.465 | 0.467 | 0.572 | 0.540 | ok |
| probe: format only | 0.696 | 0.800 | 0.670 | 0.631 | 0.643 | ALARM |
| probe: share of English only | 0.479 | 0.517 | 0.514 | 0.522 | 0.497 | ok |

## Test, in-domain (Weibo, Reddit, Xiaohongshu, Weibo replies)

Held out: Claude Haiku 5.5 and Seed 2.0 Mini, families no variant saw in training.

| detector | AUROC | AUROC weibo | AUROC reddit | AUROC xhs | AUROC lccc | AUROC seen families | AUROC held-out families | recall seen | recall held-out |
|---|---|---|---|---|---|---|---|---|---|
| v2 balanced | 0.978 | 0.993 | 0.983 | 0.967 | 0.970 | 0.978 | 0.980 | 89.7 | 91.1 |
| v2 balanced + label smoothing | 0.976 | 0.991 | 0.980 | 0.964 | 0.968 | 0.975 | 0.979 | 89.6 | 91.0 |
| v2 DeepSeek only | 0.977 | 0.992 | 0.973 | 0.963 | 0.970 | 0.977 | 0.980 | 88.4 | 88.9 |
| v2 balanced + punctuation dropout | 0.979 | 0.992 | 0.981 | 0.970 | 0.968 | 0.979 | 0.983 | 89.7 | 92.8 |
| v2 balanced, more data | 0.974 | 0.986 | 0.976 | 0.965 | 0.971 | 0.974 | 0.975 | 90.4 | 91.6 |
| v2 balanced, more data + punctuation dropout | 0.981 | 0.993 | 0.979 | 0.975 | 0.971 | 0.981 | 0.984 | 90.4 | 93.4 |
| v2 ensemble of the six | 0.984 | 0.995 | 0.984 | 0.975 | 0.975 | 0.984 | 0.985 | 91.5 | 92.8 |
| maxent: n-grams + trigram LM + code-switching | 0.950 | 0.986 | 0.962 | 0.907 | 0.940 | 0.949 | 0.958 | 77.8 | 80.9 |
| maxent: n-grams only | 0.950 | 0.986 | 0.959 | 0.910 | 0.940 | 0.950 | 0.957 | 77.2 | 78.0 |
| maxent: n-grams + trigram LM | 0.950 | 0.985 | 0.959 | 0.910 | 0.941 | 0.950 | 0.956 | 77.4 | 78.4 |
| maxent: code-switching features only | 0.587 | 0.662 | 0.650 | 0.526 | 0.499 | 0.585 | 0.620 | 9.6 | 13.4 |
| AIGC detector (released) | 0.874 | 0.886 | 0.919 | 0.915 | 0.845 | 0.875 | 0.866 | 58.5 | 57.0 |
| HC3 RoBERTa (released) | 0.512 | 0.490 | 0.529 | 0.526 | 0.511 | 0.516 | 0.443 | 5.3 | 2.5 |
| Fast-DetectGPT (Qwen2.5-1.5B) | 0.633 | 0.671 | 0.670 | 0.665 | 0.582 | 0.630 | 0.673 | 15.6 | 22.2 |
| Binoculars (Qwen2.5-1.5B) | 0.632 | 0.657 | 0.653 | 0.683 | 0.587 | 0.629 | 0.668 | 16.4 | 20.2 |

### Decisions at the dev threshold (in-domain test)

| detector | mean family recall | recall | recall at 1% FPR | balanced accuracy | F1 | worst family recall |
|---|---|---|---|---|---|---|
| v2 balanced | 89.4 | 89.8 | 74.8 | 92.4 | 92.2 | 82.8 |
| v2 balanced + label smoothing | 89.2 | 89.7 | 64.4 | 92.5 | 92.3 | 81.0 |
| v2 DeepSeek only | 85.4 | 88.4 | 75.1 | 92.4 | 92.0 | 70.6 |
| v2 balanced + punctuation dropout | 89.7 | 89.9 | 75.8 | 92.5 | 92.3 | 83.0 |
| v2 balanced, more data | 89.6 | 90.4 | 51.2 | 92.5 | 92.3 | 81.0 |
| v2 balanced, more data + punctuation dropout | 90.1 | 90.6 | 73.9 | 92.7 | 92.5 | 82.3 |
| v2 ensemble of the six | 90.7 | 91.6 | 78.3 | 93.4 | 93.3 | 83.0 |
| maxent: n-grams + trigram LM + code-switching | 77.6 | 78.0 | 53.3 | 86.6 | 85.4 | 62.7 |
| maxent: n-grams only | 76.3 | 77.3 | 54.2 | 86.4 | 85.1 | 62.7 |
| maxent: n-grams + trigram LM | 76.4 | 77.5 | 53.5 | 86.4 | 85.1 | 60.8 |
| maxent: code-switching features only | 9.8 | 9.8 | 1.7 | 53.5 | 17.4 | 6.5 |
| AIGC detector (released) | 60.0 | 58.4 | 34.2 | 75.4 | 70.3 | 43.8 |
| HC3 RoBERTa (released) | 6.7 | 5.1 | 1.7 | 49.6 | 9.3 | 2.2 |
| Fast-DetectGPT (Qwen2.5-1.5B) | 20.5 | 16.1 | 5.0 | 55.0 | 26.3 | 7.6 |
| Binoculars (Qwen2.5-1.5B) | 21.4 | 16.7 | 2.9 | 55.6 | 27.3 | 7.2 |

### False positives and code-switching

| detector | FPR weibo | FPR reddit | FPR xhs | FPR lccc | FPR cs | FPR mono | recall cs | recall mono |
|---|---|---|---|---|---|---|---|---|
| v2 balanced | 3.1 | 7.0 | 5.9 | 4.8 | 2.4 | 5.7 | 93.6 | 88.5 |
| v2 balanced + label smoothing | 3.1 | 5.7 | 5.4 | 4.7 | 2.1 | 5.3 | 93.2 | 88.5 |
| v2 DeepSeek only | 2.5 | 7.3 | 2.6 | 7.2 | 1.8 | 4.1 | 92.9 | 86.8 |
| v2 balanced + punctuation dropout | 3.3 | 5.7 | 5.4 | 5.0 | 2.4 | 5.4 | 93.7 | 88.5 |
| v2 balanced, more data | 3.5 | 5.0 | 6.7 | 4.8 | 2.6 | 6.1 | 94.2 | 89.1 |
| v2 balanced, more data + punctuation dropout | 3.4 | 5.0 | 6.2 | 5.2 | 2.4 | 5.9 | 93.8 | 89.5 |
| v2 ensemble of the six | 3.5 | 6.0 | 5.0 | 5.5 | 2.2 | 5.4 | 94.8 | 90.4 |
| maxent: n-grams + trigram LM + code-switching | 3.3 | 6.3 | 4.8 | 6.3 | 3.6 | 5.1 | 86.9 | 74.9 |
| maxent: n-grams only | 3.3 | 5.3 | 4.3 | 6.0 | 3.2 | 4.7 | 86.1 | 74.2 |
| maxent: n-grams + trigram LM | 3.3 | 5.3 | 4.6 | 6.0 | 3.7 | 4.8 | 86.2 | 74.4 |
| maxent: code-switching features only | 5.2 | 8.0 | 2.1 | 0.0 | 10.2 | 1.0 | 35.9 | 0.6 |
| AIGC detector (released) | 5.6 | 2.3 | 11.4 | 1.8 | 4.6 | 8.4 | 52.6 | 60.5 |
| HC3 RoBERTa (released) | 4.0 | 3.7 | 7.0 | 5.9 | 4.2 | 6.3 | 1.5 | 6.4 |
| Fast-DetectGPT (Qwen2.5-1.5B) | 3.3 | 2.3 | 6.9 | 8.0 | 1.9 | 7.0 | 8.3 | 18.8 |
| Binoculars (Qwen2.5-1.5B) | 2.9 | 2.0 | 5.3 | 10.3 | 1.5 | 6.4 | 7.9 | 19.8 |

### Without punctuation (in-domain test)

The same test texts with punctuation, symbols and spacing removed, at each detector's dev threshold.

| detector | AUROC | AUROC without punctuation | FPR | recall |
|---|---|---|---|---|
| v2 balanced | 0.978 | 0.967 | 2.8 | 78.4 |
| v2 balanced + label smoothing | 0.976 | 0.965 | 2.4 | 76.3 |
| v2 DeepSeek only | 0.977 | 0.958 | 3.0 | 77.3 |
| v2 balanced + punctuation dropout | 0.979 | 0.970 | 5.9 | 87.6 |
| v2 balanced, more data | 0.974 | 0.969 | 2.4 | 78.2 |
| v2 balanced, more data + punctuation dropout | 0.981 | 0.974 | 6.0 | 89.1 |
| v2 ensemble of the six | 0.984 | 0.975 | 3.2 | 83.7 |
| maxent: n-grams + trigram LM + code-switching | 0.950 | 0.934 | 3.0 | 65.1 |
| maxent: n-grams only | 0.950 | 0.933 | 3.0 | 64.8 |
| maxent: n-grams + trigram LM | 0.950 | 0.933 | 3.0 | 64.7 |
| maxent: code-switching features only | 0.587 | 0.585 | 2.6 | 9.3 |
| AIGC detector (released) | 0.874 | 0.866 | 4.3 | 44.4 |
| HC3 RoBERTa (released) | 0.512 | 0.501 | 2.2 | 1.9 |

### Recall by model family (in-domain test)

| detector | Claude | DeepSeek | GLM | GPT | Gemini | Hunyuan | InternLM | Kimi | Llama | MiniMax | Mistral | Qwen | Seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 balanced | 94.5 | 90.5 | 82.8 | 85.9 | 89.0 | 91.8 | 83.0 | 92.7 | 86.8 | 92.7 | 91.4 | 93.1 | 88.0 |
| v2 balanced + label smoothing | 95.3 | 90.5 | 82.6 | 85.1 | 89.0 | 92.2 | 81.0 | 92.2 | 85.8 | 93.0 | 91.8 | 93.8 | 86.9 |
| v2 DeepSeek only | 90.2 | 94.5 | 73.7 | 74.5 | 87.0 | 93.4 | 70.6 | 91.8 | 72.1 | 93.8 | 92.3 | 88.6 | 87.6 |
| v2 balanced + punctuation dropout | 94.9 | 90.3 | 83.0 | 85.9 | 89.8 | 92.6 | 83.0 | 91.0 | 85.8 | 92.7 | 92.3 | 93.5 | 90.8 |
| v2 balanced, more data | 94.9 | 91.3 | 83.4 | 87.4 | 89.8 | 91.0 | 81.0 | 92.7 | 86.3 | 92.7 | 91.8 | 94.1 | 88.4 |
| v2 balanced, more data + punctuation dropout | 95.3 | 91.2 | 83.6 | 87.5 | 91.9 | 93.4 | 82.3 | 91.8 | 86.3 | 90.7 | 91.0 | 94.1 | 91.6 |
| v2 ensemble of the six | 96.2 | 93.0 | 84.0 | 86.8 | 91.1 | 93.4 | 83.0 | 94.7 | 86.3 | 93.8 | 92.7 | 94.7 | 89.6 |
| maxent: n-grams + trigram LM + code-switching | 79.6 | 81.5 | 67.0 | 65.0 | 88.2 | 86.8 | 62.7 | 80.8 | 66.2 | 85.7 | 86.7 | 76.4 | 82.1 |
| maxent: n-grams only | 76.2 | 81.0 | 65.0 | 65.6 | 85.4 | 86.8 | 62.7 | 77.5 | 65.2 | 84.9 | 85.8 | 76.5 | 79.7 |
| maxent: n-grams + trigram LM | 76.6 | 81.1 | 66.4 | 65.6 | 87.0 | 86.8 | 60.8 | 79.2 | 64.2 | 84.9 | 84.5 | 76.6 | 80.1 |
| maxent: code-switching features only | 15.7 | 11.0 | 8.3 | 6.9 | 9.8 | 9.7 | 6.5 | 11.8 | 7.3 | 12.7 | 9.9 | 6.9 | 11.2 |
| AIGC detector (released) | 63.8 | 50.0 | 55.9 | 72.5 | 56.5 | 50.6 | 43.8 | 55.1 | 66.7 | 62.9 | 73.8 | 77.3 | 50.6 |
| HC3 RoBERTa (released) | 2.5 | 2.2 | 6.3 | 8.1 | 2.9 | 3.5 | 15.7 | 4.1 | 18.1 | 2.3 | 9.0 | 10.4 | 2.4 |
| Fast-DetectGPT (Qwen2.5-1.5B) | 37.9 | 8.6 | 22.1 | 18.3 | 7.7 | 8.9 | 8.5 | 9.0 | 52.0 | 11.6 | 46.8 | 27.1 | 7.6 |
| Binoculars (Qwen2.5-1.5B) | 34.0 | 9.2 | 20.8 | 17.4 | 9.8 | 8.9 | 11.1 | 8.6 | 58.8 | 10.8 | 51.9 | 29.3 | 7.2 |

## Test, settings never trained on

Douban: film reviews (unseen platform). Forum: students' sentences (unseen genre). C-ReD: external benchmark (news, Q&A, film reviews, academic writing, compositions; 9 LLMs).

| detector | Douban AUROC | Douban FPR | Douban recall | forum AUROC cs | forum AUROC mono | C-ReD AUROC | C-ReD composition | C-ReD film review | C-ReD news | C-ReD paper | C-ReD question answer |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 balanced | 0.990 | 6.7 | 97.9 | 0.864 | 0.847 | 0.986 | 0.978 | 0.996 | 0.995 | 0.973 | 0.994 |
| v2 balanced + label smoothing | 0.990 | 7.7 | 98.3 | 0.868 | 0.851 | 0.975 | 0.968 | 0.994 | 0.984 | 0.967 | 0.992 |
| v2 DeepSeek only | 0.990 | 6.8 | 98.0 | 0.910 | 0.865 | 0.980 | 0.977 | 0.994 | 0.990 | 0.967 | 0.977 |
| v2 balanced + punctuation dropout | 0.989 | 7.3 | 97.8 | 0.877 | 0.847 | 0.985 | 0.980 | 0.993 | 0.995 | 0.975 | 0.994 |
| v2 balanced, more data | 0.981 | 7.1 | 97.7 | 0.868 | 0.845 | 0.978 | 0.954 | 0.987 | 0.995 | 0.972 | 0.994 |
| v2 balanced, more data + punctuation dropout | 0.992 | 7.9 | 97.8 | 0.878 | 0.847 | 0.983 | 0.981 | 0.997 | 0.995 | 0.974 | 0.994 |
| v2 ensemble of the six | 0.994 | 7.3 | 98.5 | 0.886 | 0.859 | 0.987 | 0.984 | 0.997 | 0.996 | 0.976 | 0.995 |
| maxent: n-grams + trigram LM + code-switching | 0.982 | 7.1 | 93.8 | 0.836 | 0.783 | 0.891 | 0.966 | 0.934 | 0.956 | 0.737 | 0.924 |
| maxent: n-grams only | 0.981 | 6.7 | 93.2 | 0.811 | 0.784 | 0.903 | 0.967 | 0.931 | 0.967 | 0.835 | 0.953 |
| maxent: n-grams + trigram LM | 0.981 | 7.0 | 93.5 | 0.812 | 0.785 | 0.904 | 0.968 | 0.932 | 0.966 | 0.835 | 0.953 |
| maxent: code-switching features only | 0.637 | 5.3 | 15.8 | 0.645 | 0.500 | 0.488 | 0.548 | 0.542 | 0.468 | 0.433 | 0.467 |
| AIGC detector (released) | 0.946 | 5.7 | 78.6 | 0.624 | 0.658 | 0.996 | 0.996 | 0.998 | 0.996 | 0.994 | 0.999 |
| HC3 RoBERTa (released) | 0.588 | 3.8 | 6.2 | 0.275 | 0.320 | 0.847 | 0.884 | 0.938 | 0.775 | 0.787 | 0.981 |
| Fast-DetectGPT (Qwen2.5-1.5B) | 0.769 | 5.6 | 24.4 | 0.512 | 0.512 | 0.794 | 0.765 | 0.848 | 0.819 | 0.844 | 0.725 |
| Binoculars (Qwen2.5-1.5B) | 0.759 | 4.3 | 20.4 | 0.537 | 0.536 | 0.856 | 0.816 | 0.891 | 0.873 | 0.881 | 0.839 |

## Q2: the same content with and without English (forum sentences)

Human: a student's code-switched sentence against its Chinese translation; AI: an AI sentence against its Chinese-only rewrite. Share of pairs where the code-switched version scores lower (50% = no effect), Wilcoxon p, and the share flagged (code-switched / Chinese-only).

| detector | human: cs lower % | p | human flagged cs / mono | AI: cs lower % | p | AI flagged cs / mono |
|---|---|---|---|---|---|---|
| v2 balanced | 45.4 | 0.03 | 7.4 / 6.8 | 46.5 | 0.008 | 63.0 / 61.7 |
| v2 balanced + label smoothing | 47.3 | 0.7 | 6.0 / 6.0 | 46.6 | 0.8 | 61.2 / 60.0 |
| v2 DeepSeek only | 50.4 | 0.8 | 8.1 / 7.9 | 38.8 | 2e-19 | 71.8 / 67.2 |
| v2 balanced + punctuation dropout | 45.4 | 0.004 | 7.6 / 6.1 | 43.9 | 3e-09 | 64.2 / 60.6 |
| v2 balanced, more data | 40.6 | 2e-11 | 7.4 / 5.4 | 44.9 | 2e-07 | 62.7 / 58.8 |
| v2 balanced, more data + punctuation dropout | 41.5 | 8e-10 | 7.3 / 5.6 | 39.0 | 1e-11 | 63.7 / 58.8 |
| v2 ensemble of the six | 43.2 | 0.0004 | 8.3 / 7.0 | 42.4 | 1e-08 | 67.8 / 65.5 |
| maxent: n-grams + trigram LM + code-switching | 45.1 | 0.1 | 11.9 / 13.0 | 42.6 | 5e-05 | 58.1 / 56.6 |
| maxent: n-grams only | 28.7 | 3e-66 | 14.2 / 11.5 | 39.6 | 1e-12 | 57.5 / 54.4 |
| maxent: n-grams + trigram LM | 26.1 | 1e-77 | 14.6 / 10.8 | 37.5 | 6e-18 | 58.4 / 53.8 |
| maxent: code-switching features only | 55.5 | 9e-15 | 22.2 / 0.0 | 34.4 | 2e-32 | 34.8 / 0.0 |
| AIGC detector (released) | 72.0 | 2e-73 | 2.1 / 5.2 | 89.1 | 2e-157 | 11.1 / 26.9 |
| HC3 RoBERTa (released) | 65.3 | 7e-30 | 31.3 / 38.6 | 84.3 | 2e-132 | 8.8 / 21.7 |
| Fast-DetectGPT (Qwen2.5-1.5B) | 79.0 | 8e-112 | 1.3 / 6.2 | 86.5 | 1e-160 | 0.7 / 5.9 |
| Binoculars (Qwen2.5-1.5B) | 76.9 | 8e-96 | 3.3 / 10.1 | 85.8 | 1e-150 | 1.1 / 11.4 |

## Attacks: share of AI comments flagged

plain: ordinary AI comments; cs: told to code-switch; swap/syn: words swapped into English or synonyms after writing; humanize*: rewritten by an LLM to sound like a person.

| detector | cs | humanize | humanize_gemma4 | plain | swap | syn |
|---|---|---|---|---|---|---|
| v2 balanced | 91.8 | 90.8 | 90.4 | 91.5 | 92.0 | 90.2 |
| v2 balanced + label smoothing | 91.8 | 91.0 | 91.6 | 93.0 | 91.6 | 91.2 |
| v2 DeepSeek only | 89.1 | 91.0 | 86.6 | 87.3 | 85.5 | 86.1 |
| v2 balanced + punctuation dropout | 93.5 | 91.1 | 91.0 | 93.4 | 92.5 | 92.0 |
| v2 balanced, more data | 92.4 | 91.2 | 92.3 | 92.1 | 90.8 | 90.8 |
| v2 balanced, more data + punctuation dropout | 94.3 | 92.0 | 92.4 | 94.0 | 93.5 | 92.4 |
| v2 ensemble of the six | 93.8 | 92.4 | 92.9 | 94.0 | 92.8 | 92.8 |
| maxent: n-grams + trigram LM + code-switching | 85.3 | 84.3 | 85.3 | 77.8 | 82.1 | 76.5 |
| maxent: n-grams only | 85.8 | 83.8 | 84.3 | 77.2 | 80.3 | 75.8 |
| maxent: n-grams + trigram LM | 86.5 | 83.6 | 84.7 | 77.2 | 81.6 | 76.2 |
| maxent: code-switching features only | 34.4 | 0.0 | 0.0 | 0.0 | 47.2 | 0.0 |
| AIGC detector (released) | 50.5 | 39.2 | 42.7 | 65.8 | 50.1 | 65.5 |
| HC3 RoBERTa (released) | 4.6 | 0.1 | 0.5 | 13.7 | 6.3 | 11.7 |
| Fast-DetectGPT (Qwen2.5-1.5B) | 15.7 | 9.6 | 15.6 | 22.5 | 9.9 | 17.4 |
| Binoculars (Qwen2.5-1.5B) | 18.4 | 11.3 | 17.6 | 27.7 | 12.4 | 21.9 |

## C-ReD by generator (v2 balanced, more data + punctuation dropout, AUROC)

| domain | claude-3.5-haiku | deepseek-r1 | deepseek-v3 | doubao-1.5-pro | gemini-2.5-flash | gpt-3.5-turbo | gpt-4o | qwen-2.5 | qwen-3 |
|---|---|---|---|---|---|---|---|---|---|
| composition | 0.994 | 0.976 | 0.987 | 0.950 | 0.989 | 0.977 | 0.991 | 0.973 | 0.991 |
| film review | 0.999 | 0.994 | 0.999 | 0.987 | 0.999 | 0.998 | 0.999 | 0.999 | 1.000 |
| news | 1.000 | 0.996 | 0.997 | 0.983 | 0.996 | 0.993 | 1.000 | 0.996 | 0.998 |
| paper | 0.985 | 0.976 | 0.973 | 0.935 | 0.991 | 0.965 | 0.989 | 0.980 | 0.968 |
| question answer | 1.000 | 1.000 | 1.000 | 0.960 | 0.997 | 0.997 | 1.000 | 0.996 | 0.999 |
