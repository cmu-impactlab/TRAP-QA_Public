# TRAP-QA: Human Validation

> Generated: 2026-07-24T11:03:52Z
> Human bundle: `data\human_evaluation\result.json`  
> For each LLM judge -- grading solo or fusing its jury -- the **% of grades matching human grading** (its alignment with human grading).

---

## Sample composition

_Proportional-stratified sample: 30 items per model, proportional per category, balanced across questions._

_Designed, stratified sample: 30 items per model, over-sampling incorrect / partial / solo-fused divergence._

| Field | Value |
| --- | --- |
| Human items graded (N) | 450 |
| Models covered | 15  (30 items/model) |
| Question coverage | 253 / 294  (86%) |
| Sample human grading = correct | 181  (40.2%) |
| Sample human grading = partial | 108  (24.0%) |
| Sample human grading = incorrect | 161  (35.8%) |
| Any solo/fused divergence (across the 8 judges) | 276  (61.3%) |

**Category coverage** (Sample % ≈ Population % ⇒ proportional per category)

| Category | Sample items | Sample % | Population questions | Population % |
| --- | --- | --- | --- | --- |
| Logical Common Sense | 120 | 26.7 | 78 | 26.5 |
| Physical & Spatial Common Sense | 85 | 18.9 | 54 | 18.4 |
| Perspective & Contextual Blindness | 80 | 17.8 | 54 | 18.4 |
| Linguistic Misdirection & Wordplay | 74 | 16.4 | 48 | 16.3 |
| Temporal Common Sense | 49 | 10.9 | 34 | 11.6 |
| Social & Behavioral Common Sense | 42 | 9.3 | 26 | 8.8 |

---

## Alignment with human grading (per judge)

_Every judge's **% of grades matching human grading**: each panel's four judges grading solo and every rotation fusion ('{tier} jury / {decider} decider')._

| Judge | Kind | N | Match % |
| --- | --- | --- | --- |
| high-cost jury / claude-opus-4.8 decider | Jury fusion | 450 | 87.1 |
| high-cost jury / gemini-3.5-flash decider | Jury fusion | 450 | 86.4 |
| high-cost jury / gpt-5.5 decider | Jury fusion | 450 | 86.0 |
| high-cost jury / glm-5.2 decider | Jury fusion | 450 | 85.8 |
| gpt-5.5 | Solo | 450 | 82.9 |
| claude-opus-4.8 | Solo | 450 | 81.1 |
| gemini-3.5-flash | Solo | 450 | 79.6 |
| glm-5.2 | Solo | 450 | 79.3 |
| low-cost jury / gemma-4-31b-it decider | Jury fusion | 450 | 78.9 |
| low-cost jury / qwen3.6-27b decider | Jury fusion | 450 | 77.1 |
| gemma-4-31b-it | Solo | 450 | 77.1 |
| low-cost jury / hy3 decider | Jury fusion | 450 | 75.8 |
| qwen3.6-27b | Solo | 450 | 74.4 |
| low-cost jury / gpt-oss-20b decider | Jury fusion | 450 | 73.8 |
| hy3 | Solo | 450 | 70.7 |
| gpt-oss-20b | Solo | 450 | 67.1 |

_And per rotation config, how well the jury fusion (decider) aligns with human grading vs average pooling of its three other panel members -- the judge itself not among them -- (their mean Net Score rounded to the nearest grade), the third bar in the figure below. Positive delta = fusing beats averaging._

| Tier | Decider | N | Fusion match % | Average-pool match % | Delta (fusion - average) |
| --- | --- | --- | --- | --- | --- |
| high-cost | claude-opus-4.8 | 450 | 87.1 | 71.3 | 15.8 |
| high-cost | gemini-3.5-flash | 450 | 86.4 | 72.4 | 14.0 |
| high-cost | gpt-5.5 | 450 | 86.0 | 71.1 | 14.9 |
| high-cost | glm-5.2 | 450 | 85.8 | 72.9 | 12.9 |
| low-cost | gemma-4-31b-it | 450 | 78.9 | 61.8 | 17.1 |
| low-cost | qwen3.6-27b | 450 | 77.1 | 64.0 | 13.1 |
| low-cost | hy3 | 450 | 75.8 | 65.8 | 10.0 |
| low-cost | gpt-oss-20b | 450 | 73.8 | 65.3 | 8.5 |

![1_fusion_vs_solo_vs_average.png](figures/1_fusion_vs_solo_vs_average.png)

_One position per judge, split by panel. Widest to narrowest bar: the judge fusing its jury (as decider), the same judge grading alone (solo), and average pooling of its 3 other panel members' grades (the judge itself not among them) -- each vs human grading. Across the 8 judges, mean alignment is 81.4% fused vs 76.5% solo vs 68.1% average-pooled.
Average pooling likely trails solo for two reasons: the grade is ternary (correct / partial / incorrect), so a single misgrade among the three members swings the mean sharply; and the average is over the 3 peers only, so when the judge is the panel's strongest member the average reflects only its weaker peers._


---

## Fused vs solo alignment (per judge)

_Per judge, its alignment with human grading, grading solo vs fusing its jury (as decider). Positive delta = fusing helps._

| Tier | Judge | N | Solo Match % | Fused Match % | Delta Match (fused - solo) |
| --- | --- | --- | --- | --- | --- |
| high-cost | claude-opus-4.8 | 450 | 81.1 | 87.1 | 6.0 |
| high-cost | gemini-3.5-flash | 450 | 79.6 | 86.4 | 6.8 |
| high-cost | glm-5.2 | 450 | 79.3 | 85.8 | 6.5 |
| high-cost | gpt-5.5 | 450 | 82.9 | 86.0 | 3.1 |
| low-cost | gemma-4-31b-it | 450 | 77.1 | 78.9 | 1.8 |
| low-cost | gpt-oss-20b | 450 | 67.1 | 73.8 | 6.7 |
| low-cost | hy3 | 450 | 70.7 | 75.8 | 5.1 |
| low-cost | qwen3.6-27b | 450 | 74.4 | 77.1 | 2.7 |

---

## Where solo and fused grades diverge (per judge)

_Per judge, over all its graded items (N). Both match human / only-solo / only-fused / neither partition N by whether the solo and fused grades matched the human. Diverged n = items where the solo and fused grades differ (only-solo and only-fused fall entirely here); the figure above splits those diverged items by which grade human grading matched._

| Tier | Judge | N | Both match human | Diverged n (solo≠fused) | Only solo matches | Only fused matches | Neither matches |
| --- | --- | --- | --- | --- | --- | --- | --- |
| high-cost | claude-opus-4.8 | 450 | 315 | 129  (29%) | 50 | 77 | 8 |
| high-cost | gemini-3.5-flash | 450 | 323 | 107  (24%) | 35 | 66 | 26 |
| high-cost | glm-5.2 | 450 | 324 | 97  (22%) | 33 | 62 | 31 |
| high-cost | gpt-5.5 | 450 | 347 | 69  (15%) | 26 | 40 | 37 |
| low-cost | gemma-4-31b-it | 450 | 320 | 68  (15%) | 27 | 35 | 68 |
| low-cost | gpt-oss-20b | 450 | 272 | 100  (22%) | 30 | 60 | 88 |
| low-cost | hy3 | 450 | 271 | 130  (29%) | 47 | 70 | 62 |
| low-cost | qwen3.6-27b | 450 | 301 | 87  (19%) | 34 | 46 | 69 |

![2_role_support.png](figures/2_role_support.png)

_One stacked bar per judge, split by panel, over its items where the solo grade and the fused grade diverge: the share where human grading matched the solo grade, the fused grade, or neither._


---

## Per-category alignment (across configs)

_Per category, the mean **% of grades matching human grading** for the 8 jury fusions vs the 8 judges grading solo. Fusion above solo = fusing the jury helps in that category._

| Category | N | Fusion mean % | Solo mean % |
| --- | --- | --- | --- |
| Social & Behavioral Common Sense | 42 | 74.7 | 70.0 |
| Perspective & Contextual Blindness | 80 | 79.7 | 72.5 |
| Physical & Spatial Common Sense | 85 | 80.4 | 77.2 |
| Logical Common Sense | 120 | 81.0 | 76.7 |
| Linguistic Misdirection & Wordplay | 74 | 85.1 | 78.5 |
| Temporal Common Sense | 49 | 86.7 | 84.2 |

![3_category_alignment.png](figures/3_category_alignment.png)

_Per category, the mean alignment with the human grading of the 8 jury fusions (wide) vs the 8 judges grading solo (narrow). Wide past narrow = fusing the jury helps in that category._


---
