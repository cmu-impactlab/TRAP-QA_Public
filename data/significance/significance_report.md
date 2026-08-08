# TRAP-QA: Standard errors, paired tests, and reweighted agreement

> Run: `high-cost-claude` (294 questions, 15 candidate models). Exact calculation, no random seed.

---

## Net Score and standard error

_Standard error of the mean per-question score (+1 / 0 / -1) over the questions, in percentage points._

| # | Model | Net Score (%) | Standard error |
| --- | --- | --- | --- |
| 1 | gpt-5.5 | 52.0 | 4.6 |
| 2 | claude-opus-4.8 | 51.0 | 4.7 |
| 3 | gemini-3.5-flash | 48.3 | 4.7 |
| 4 | kimi-k2.6 | 45.9 | 4.9 |
| 5 | deepseek-v4-pro | 45.6 | 4.9 |
| 6 | hy3 | 45.6 | 4.9 |
| 7 | qwen3.7-max | 40.8 | 5.0 |
| 8 | gemma-4-31b-it | 32.0 | 5.3 |
| 9 | glm-5.2 | 29.6 | 5.2 |
| 10 | grok-4.3 | 28.6 | 5.3 |
| 11 | mimo-v2.5-pro | 24.1 | 5.4 |
| 12 | qwen3.6-27b | 19.7 | 5.5 |
| 13 | seed-2.0-lite | 12.9 | 5.6 |
| 14 | minimax-m3 | 12.9 | 5.5 |
| 15 | nemotron-3-ultra-550b-a55b | 10.2 | 5.6 |

---

## Paired bootstrap tests between models

_105 pairs, Holm-corrected. 50 differ significantly at the 0.05 level. Difference = Net Score of A minus Net Score of B, in percentage points._

| Model A | Model B | Difference | p | Holm p | Significant |
| --- | --- | --- | --- | --- | --- |
| gpt-5.5 | claude-opus-4.8 | 1.0 | 0.85 | 1 | no |
| gpt-5.5 | gemini-3.5-flash | 3.7 | 0.43 | 1 | no |
| gpt-5.5 | kimi-k2.6 | 6.1 | 0.17 | 1 | no |
| gpt-5.5 | deepseek-v4-pro | 6.5 | 0.17 | 1 | no |
| gpt-5.5 | hy3 | 6.5 | 0.16 | 1 | no |
| gpt-5.5 | qwen3.7-max | 11.2 | 0.017 | 0.72 | no |
| gpt-5.5 | gemma-4-31b-it | 20.1 | 0.00011 | 0.0074 | yes |
| gpt-5.5 | glm-5.2 | 22.4 | 1.3e-05 | 0.00093 | yes |
| gpt-5.5 | grok-4.3 | 23.5 | 1e-05 | 0.00076 | yes |
| gpt-5.5 | mimo-v2.5-pro | 27.9 | 7.2e-07 | 5.8e-05 | yes |
| gpt-5.5 | qwen3.6-27b | 32.3 | 4e-09 | 3.6e-07 | yes |
| gpt-5.5 | seed-2.0-lite | 39.1 | 7.4e-12 | 7.4e-10 | yes |
| gpt-5.5 | minimax-m3 | 39.1 | 7.8e-13 | 8e-11 | yes |
| gpt-5.5 | nemotron-3-ultra-550b-a55b | 41.8 | 3.7e-13 | 3.9e-11 | yes |
| claude-opus-4.8 | gemini-3.5-flash | 2.7 | 0.58 | 1 | no |
| claude-opus-4.8 | kimi-k2.6 | 5.1 | 0.25 | 1 | no |
| claude-opus-4.8 | deepseek-v4-pro | 5.4 | 0.28 | 1 | no |
| claude-opus-4.8 | hy3 | 5.4 | 0.28 | 1 | no |
| claude-opus-4.8 | qwen3.7-max | 10.2 | 0.037 | 1 | no |
| claude-opus-4.8 | gemma-4-31b-it | 19.0 | 0.00012 | 0.0082 | yes |
| claude-opus-4.8 | glm-5.2 | 21.4 | 1.3e-05 | 0.00096 | yes |
| claude-opus-4.8 | grok-4.3 | 22.4 | 1.1e-05 | 0.00081 | yes |
| claude-opus-4.8 | mimo-v2.5-pro | 26.9 | 2.3e-07 | 1.9e-05 | yes |
| claude-opus-4.8 | qwen3.6-27b | 31.3 | 1e-09 | 9.7e-08 | yes |
| claude-opus-4.8 | seed-2.0-lite | 38.1 | 3.3e-12 | 3.3e-10 | yes |
| claude-opus-4.8 | minimax-m3 | 38.1 | 7.2e-13 | 7.4e-11 | yes |
| claude-opus-4.8 | nemotron-3-ultra-550b-a55b | 40.8 | 2.4e-13 | 2.6e-11 | yes |
| gemini-3.5-flash | kimi-k2.6 | 2.4 | 0.63 | 1 | no |
| gemini-3.5-flash | deepseek-v4-pro | 2.7 | 0.58 | 1 | no |
| gemini-3.5-flash | hy3 | 2.7 | 0.59 | 1 | no |
| gemini-3.5-flash | qwen3.7-max | 7.5 | 0.12 | 1 | no |
| gemini-3.5-flash | gemma-4-31b-it | 16.3 | 0.00063 | 0.036 | yes |
| gemini-3.5-flash | glm-5.2 | 18.7 | 0.00016 | 0.01 | yes |
| gemini-3.5-flash | grok-4.3 | 19.7 | 0.00015 | 0.0096 | yes |
| gemini-3.5-flash | mimo-v2.5-pro | 24.1 | 5.7e-06 | 0.00044 | yes |
| gemini-3.5-flash | qwen3.6-27b | 28.6 | 4.8e-07 | 3.9e-05 | yes |
| gemini-3.5-flash | seed-2.0-lite | 35.4 | 8.9e-10 | 8.4e-08 | yes |
| gemini-3.5-flash | minimax-m3 | 35.4 | 1.4e-10 | 1.3e-08 | yes |
| gemini-3.5-flash | nemotron-3-ultra-550b-a55b | 38.1 | 4.1e-11 | 4.1e-09 | yes |
| kimi-k2.6 | deepseek-v4-pro | 0.3 | 0.97 | 1 | no |
| kimi-k2.6 | hy3 | 0.3 | 0.97 | 1 | no |
| kimi-k2.6 | qwen3.7-max | 5.1 | 0.28 | 1 | no |
| kimi-k2.6 | gemma-4-31b-it | 13.9 | 0.0056 | 0.26 | no |
| kimi-k2.6 | glm-5.2 | 16.3 | 0.00059 | 0.034 | yes |
| kimi-k2.6 | grok-4.3 | 17.3 | 0.00054 | 0.033 | yes |
| kimi-k2.6 | mimo-v2.5-pro | 21.8 | 1.7e-05 | 0.0012 | yes |
| kimi-k2.6 | qwen3.6-27b | 26.2 | 2.1e-06 | 0.00017 | yes |
| kimi-k2.6 | seed-2.0-lite | 33.0 | 5.7e-09 | 5.1e-07 | yes |
| kimi-k2.6 | minimax-m3 | 33.0 | 6.8e-10 | 6.4e-08 | yes |
| kimi-k2.6 | nemotron-3-ultra-550b-a55b | 35.7 | 2.2e-10 | 2.1e-08 | yes |
| deepseek-v4-pro | hy3 | 0.0 | 1 | 1 | no |
| deepseek-v4-pro | qwen3.7-max | 4.8 | 0.36 | 1 | no |
| deepseek-v4-pro | gemma-4-31b-it | 13.6 | 0.011 | 0.48 | no |
| deepseek-v4-pro | glm-5.2 | 16.0 | 0.0016 | 0.085 | no |
| deepseek-v4-pro | grok-4.3 | 17.0 | 0.0011 | 0.058 | no |
| deepseek-v4-pro | mimo-v2.5-pro | 21.4 | 0.00018 | 0.011 | yes |
| deepseek-v4-pro | qwen3.6-27b | 25.9 | 1.3e-05 | 0.00093 | yes |
| deepseek-v4-pro | seed-2.0-lite | 32.7 | 9.8e-08 | 8.3e-06 | yes |
| deepseek-v4-pro | minimax-m3 | 32.7 | 6e-09 | 5.2e-07 | yes |
| deepseek-v4-pro | nemotron-3-ultra-550b-a55b | 35.4 | 1.8e-09 | 1.7e-07 | yes |
| hy3 | qwen3.7-max | 4.8 | 0.32 | 1 | no |
| hy3 | gemma-4-31b-it | 13.6 | 0.0056 | 0.26 | no |
| hy3 | glm-5.2 | 16.0 | 0.0018 | 0.092 | no |
| hy3 | grok-4.3 | 17.0 | 0.001 | 0.058 | no |
| hy3 | mimo-v2.5-pro | 21.4 | 8.9e-05 | 0.0061 | yes |
| hy3 | qwen3.6-27b | 25.9 | 1.7e-06 | 0.00013 | yes |
| hy3 | seed-2.0-lite | 32.7 | 1.2e-08 | 1e-06 | yes |
| hy3 | minimax-m3 | 32.7 | 2.7e-09 | 2.4e-07 | yes |
| hy3 | nemotron-3-ultra-550b-a55b | 35.4 | 3.4e-10 | 3.2e-08 | yes |
| qwen3.7-max | gemma-4-31b-it | 8.8 | 0.061 | 1 | no |
| qwen3.7-max | glm-5.2 | 11.2 | 0.016 | 0.71 | no |
| qwen3.7-max | grok-4.3 | 12.2 | 0.032 | 1 | no |
| qwen3.7-max | mimo-v2.5-pro | 16.7 | 0.0023 | 0.11 | no |
| qwen3.7-max | qwen3.6-27b | 21.1 | 5.1e-05 | 0.0036 | yes |
| qwen3.7-max | seed-2.0-lite | 27.9 | 3.8e-07 | 3.2e-05 | yes |
| qwen3.7-max | minimax-m3 | 27.9 | 1.7e-07 | 1.4e-05 | yes |
| qwen3.7-max | nemotron-3-ultra-550b-a55b | 30.6 | 8.2e-08 | 7.1e-06 | yes |
| gemma-4-31b-it | glm-5.2 | 2.4 | 0.65 | 1 | no |
| gemma-4-31b-it | grok-4.3 | 3.4 | 0.52 | 1 | no |
| gemma-4-31b-it | mimo-v2.5-pro | 7.8 | 0.17 | 1 | no |
| gemma-4-31b-it | qwen3.6-27b | 12.2 | 0.025 | 1 | no |
| gemma-4-31b-it | seed-2.0-lite | 19.0 | 0.00055 | 0.033 | yes |
| gemma-4-31b-it | minimax-m3 | 19.0 | 0.00026 | 0.016 | yes |
| gemma-4-31b-it | nemotron-3-ultra-550b-a55b | 21.8 | 0.00014 | 0.0094 | yes |
| glm-5.2 | grok-4.3 | 1.0 | 0.88 | 1 | no |
| glm-5.2 | mimo-v2.5-pro | 5.4 | 0.33 | 1 | no |
| glm-5.2 | qwen3.6-27b | 9.9 | 0.074 | 1 | no |
| glm-5.2 | seed-2.0-lite | 16.7 | 0.002 | 0.098 | no |
| glm-5.2 | minimax-m3 | 16.7 | 0.0014 | 0.076 | no |
| glm-5.2 | nemotron-3-ultra-550b-a55b | 19.4 | 0.00054 | 0.033 | yes |
| grok-4.3 | mimo-v2.5-pro | 4.4 | 0.43 | 1 | no |
| grok-4.3 | qwen3.6-27b | 8.8 | 0.091 | 1 | no |
| grok-4.3 | seed-2.0-lite | 15.6 | 0.0052 | 0.24 | no |
| grok-4.3 | minimax-m3 | 15.6 | 0.0035 | 0.17 | no |
| grok-4.3 | nemotron-3-ultra-550b-a55b | 18.4 | 0.00084 | 0.047 | yes |
| mimo-v2.5-pro | qwen3.6-27b | 4.4 | 0.48 | 1 | no |
| mimo-v2.5-pro | seed-2.0-lite | 11.2 | 0.077 | 1 | no |
| mimo-v2.5-pro | minimax-m3 | 11.2 | 0.052 | 1 | no |
| mimo-v2.5-pro | nemotron-3-ultra-550b-a55b | 13.9 | 0.022 | 0.89 | no |
| qwen3.6-27b | seed-2.0-lite | 6.8 | 0.21 | 1 | no |
| qwen3.6-27b | minimax-m3 | 6.8 | 0.19 | 1 | no |
| qwen3.6-27b | nemotron-3-ultra-550b-a55b | 9.5 | 0.1 | 1 | no |
| seed-2.0-lite | minimax-m3 | 0.0 | 1 | 1 | no |
| seed-2.0-lite | nemotron-3-ultra-550b-a55b | 2.7 | 0.66 | 1 | no |
| minimax-m3 | nemotron-3-ultra-550b-a55b | 2.7 | 0.65 | 1 | no |

---

## Agreement of the high-cost Claude-decider jury fusion with human grades

_On the 450 sampled responses as drawn: **87.1%**. Reweighted to all 4,410 responses: **94.7%** (standard error 0.6)._

The validation sample over-represents harder responses: those graded incorrect or partial, and those on which the solo and fused grades of at least one of the eight judges differ (61.3% of the sample, 26.0% of all responses). To correct for this, the responses are divided into 6 strata: the three grades of the high-cost Claude-decider jury fusion, each split by whether solo and fused grades differ. The match rate of each stratum comes from the sample and is weighted by the stratum's share of all responses.

| Fused grade | Solo and fused grades | All responses | Share of all (%) | Sampled | Share of sample (%) | Match with human grade (%) |
| --- | --- | --- | --- | --- | --- | --- |
| correct | agree | 2,308 | 52.3 | 83 | 18.4 | 100.0 |
| correct | differ | 429 | 9.7 | 72 | 16.0 | 83.3 |
| partial | agree | 115 | 2.6 | 24 | 5.3 | 100.0 |
| partial | differ | 289 | 6.6 | 97 | 21.6 | 78.4 |
| incorrect | agree | 840 | 19.0 | 67 | 14.9 | 100.0 |
| incorrect | differ | 429 | 9.7 | 107 | 23.8 | 76.6 |
