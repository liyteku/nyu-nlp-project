# v2 data

## Texts per platform, split and label

| platform | train human | train AI | dev human | dev AI | test human | test AI |
|---|---|---|---|---|---|---|
| weibo | 14723 | 8088 | 1500 | 2658 | 1500 | 2562 |
| reddit | 900 | 3249 | 300 | 1100 | 300 | 1050 |
| xhs | 9593 | 12209 | 3207 | 3175 | 3201 | 2620 |
| lccc | 3600 | 5898 | 1200 | 869 | 1200 | 1382 |
| douban | 0 | 0 | 0 | 0 | 3000 | 4152 |
| forum | 0 | 0 | 0 | 0 | 3915 | 2462 |
| attack | 0 | 0 | 0 | 0 | 0 | 6218 |
| cred | 0 | 0 | 0 | 0 | 2000 | 4500 |

## AI texts of the in-domain platforms by model family

Claude and Seed write only for test groups (held out).

| family | train | dev | test |
|---|---|---|---|
| DeepSeek | 12813 | 2858 | 3300 |
| Qwen | 3314 | 989 | 919 |
| GPT | 2823 | 874 | 818 |
| Gemini | 2651 | 814 | 246 |
| GLM | 1818 | 540 | 494 |
| MiniMax | 1130 | 310 | 259 |
| Hunyuan | 1116 | 310 | 257 |
| Kimi | 1088 | 305 | 245 |
| Mistral | 988 | 277 | 233 |
| Llama | 958 | 254 | 204 |
| InternLM | 616 | 213 | 153 |
| Seed | 0 | 0 | 251 |
| Claude | 0 | 0 | 235 |
| Gemma | 129 | 58 | 0 |

## OpenRouter generation: planned texts

| model | planned | accepted | accepted % |
|---|---|---|---|
| claude-haiku-5.5 | 360 | 325 | 90.3 |
| deepseek-v4.1-flash | 1608 | 1532 | 95.3 |
| gemini-3.5-flash-lite | 1607 | 1508 | 93.8 |
| glm-5.3-flash | 1607 | 1589 | 98.9 |
| gpt-6-luna | 1608 | 1585 | 98.6 |
| hy4-flash | 1610 | 1588 | 98.6 |
| kimi-k2.5 | 1610 | 1552 | 96.4 |
| llama-4-scout | 1609 | 1318 | 81.9 |
| minimax-m3.1-flash | 1608 | 1599 | 99.4 |
| mistral-small-2603 | 1607 | 1458 | 90.7 |
| qwen3.8-flash | 1607 | 1574 | 97.9 |
| seed-2.0-mini | 361 | 350 | 97.0 |

## OpenRouter generation: training-only supplement

| model | planned | accepted | accepted % |
|---|---|---|---|
| deepseek-v4.1-flash | 4915 | 4287 | 87.2 |
| gemini-3.5-flash-lite | 200 | 170 | 85.0 |
| glm-5.3-flash | 200 | 200 | 100.0 |
| gpt-6-luna | 200 | 200 | 100.0 |
| hy4-flash | 200 | 195 | 97.5 |
| kimi-k2.5 | 200 | 184 | 92.0 |
| llama-4-scout | 200 | 188 | 94.0 |
| minimax-m3.1-flash | 200 | 200 | 100.0 |
| mistral-small-2603 | 200 | 140 | 70.0 |
| qwen3.8-flash | 200 | 200 | 100.0 |

OpenRouter requests: 48265, total cost $3.01 (descriptions, every attempt, all passes).

## Training mix (texts per label in each cell; the same for every variant)

| cell | texts per label |
|---|---|
| lccc/mono | 2713 |
| reddit/cs | 450 |
| reddit/mono | 450 |
| weibo/cs | 2000 |
| weibo/mono | 2000 |
| xhs/cs | 543 |
| xhs/mono | 3457 |

Total 23226 texts. Balanced AI side by family: Qwen 1546, DeepSeek 1545, GPT 1163, Gemini 1162, GLM 1139, Hunyuan 923, MiniMax 922, Kimi 916, Mistral 896, Llama 858, InternLM 427, Gemma 116 (DeepSeek 13.3%).
