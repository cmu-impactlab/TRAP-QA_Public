# TRAP-QA Analysis Report

> Generated: 2026-07-26T07:09:04Z
> Source file: `high-cost-claude`
> Final decision: **Decider (claude-opus-4.8)**
> Scoring — **Net Score**, averaged across all questions and presented as a percentage.

---

## Summary

| Metric | Value |
| --- | --- |
| Questions | 294 |
| Candidate models | 15 |
| Mean Net Score across models | 33.3 |
| Best model (Net Score) | openai/gpt-5.5 (52.0) |
| Worst model (Net Score) | nvidia/nemotron-3-ultra-550b-a55b (10.2) |
| Hardest category (Net Score) | Perspective & Contextual Blindness (5.2) |
| Inter-judge disagreement | 632 / 4410 (14.3%) |
| Questions with a partial rubric defined | 75 / 294 (25.5%) |
| ...of those, used a partial grade | 60 / 75 (80.0%) |

---

## Model Scoreboard

| Rank | Model | Net Score (%) | Responses Graded |
| --- | --- | --- | --- |
| 1 | openai/gpt-5.5 | 52.0 | 294 |
| 2 | anthropic/claude-opus-4.8 | 51.0 | 294 |
| 3 | google/gemini-3.5-flash | 48.3 | 294 |
| 4 | moonshotai/kimi-k2.6 | 45.9 | 294 |
| 5 | deepseek/deepseek-v4-pro | 45.6 | 294 |
| 5 | tencent/hy3 | 45.6 | 294 |
| 7 | qwen/qwen3.7-max | 40.8 | 294 |
| 8 | google/gemma-4-31b-it | 32.0 | 294 |
| 9 | z-ai/glm-5.2 | 29.6 | 294 |
| 10 | x-ai/grok-4.3 | 28.6 | 294 |
| 11 | xiaomi/mimo-v2.5-pro | 24.1 | 294 |
| 12 | qwen/qwen3.6-27b | 19.7 | 294 |
| 13 | bytedance-seed/seed-2.0-lite | 12.9 | 294 |
| 13 | minimax/minimax-m3 | 12.9 | 294 |
| 15 | nvidia/nemotron-3-ultra-550b-a55b | 10.2 | 294 |

_Method: ranked by **Net Score** (rationale in the header)._

![01_scoreboard_net_score.png](figures/01_scoreboard_net_score.png)


---

## Question Difficulty

_Method: difficulty = mean **Net Score (%)** over models; higher = more models catch the trap._

- Questions: **294**
- Ceiling (every model correct): **68** (23.1%)
- Floor (every model wrong): **27** (9.2%)
- Discriminating (mixed): **199** (67.7%)

**How many models solve each question**

| Models correct (band) | Number of Questions | Percent of Questions |
| --- | --- | --- |
| None (0) | 27 | 9.2 |
| 1-4 | 51 | 17.3 |
| 5-8 | 40 | 13.6 |
| 9-12 | 51 | 17.3 |
| 13-14 | 57 | 19.4 |
| All (15) | 68 | 23.1 |

**Zero-correct questions — 27**

11, 16, 18, 40, 56, 59, 69, 81, 90, 95, 98, 111, 113, 116, 117, 125, 126, 145, 164, 175, 191, 197, 207, 225, 236, 280, 289

![08_models_correct_bands_pie.png](figures/08_models_correct_bands_pie.png)

_Each question binned by how many of the models answered it fully correctly: None = a blind spot no model solved, All = every model got it, and the bands in between are where the models split._


---

## Categories

- Cross-model agreement on category difficulty (mean pairwise Spearman): **0.724**
_Method: **Spearman rank** correlation (not Pearson) — we care whether models agree on the ORDER of category difficulty, not the absolute Net Score, and rank correlation is robust to models sitting at different overall levels. 1 = perfect agreement on hardest-to-easiest._

**Per-category difficulty**

| Category | Number of Questions | Graded Responses | Net Score (%) |
| --- | --- | --- | --- |
| Perspective & Contextual Blindness | 54 | 810 | 5.2 |
| Linguistic Misdirection & Wordplay | 48 | 720 | 18.5 |
| Logical Common Sense | 78 | 1170 | 41.5 |
| Physical & Spatial Common Sense | 54 | 810 | 42.6 |
| Social & Behavioral Common Sense | 26 | 390 | 44.6 |
| Temporal Common Sense | 34 | 510 | 56.7 |

![20_category_difficulty_bar.png](figures/20_category_difficulty_bar.png)

_Each category's mean Net Score over all of its graded responses (one response = one model on one question). Lower bars = harder categories where models are fooled more often; higher = categories models handle well._


---

## Partial Usage

- Partial grades out of all failures (partial / (partial + incorrect)): **404** / 1673 (24.1%)  _— how often a failing answer is a near-miss rather than fully fooled; the per-model / per-category split is in the Partial_Usage sheet._
- Questions with a partial rubric defined: **75** / 294 (25.5%)
- Of those, a partial grade was used in the graded responses: **60** / 75 (80.0%)
- No partials on questions lacking a partial rubric (consistent with the rubrics)

---

## Item Discrimination

> Does a question separate higher-performing models from lower-performing ones? We correlate per-model correctness on the question with each model's overall ability.
> Positive = higher-performing models catch the trap and lower-performing ones fall for it (the question separates by ability). Near 0 = uninformative. NEGATIVE = lower-performing models pass while higher-performing ones fail -> a sign the higher-performing models OVERTHINK the question.
> Undefined for questions every model passes or every model fails (no variation to correlate).

- Questions scored (had pass/fail variation): **199**
- Mean discrimination: **0.241**
- Negative — higher-performing models overthink these: **37**  ·  low or negative discrimination (<0.1): **54**

---
