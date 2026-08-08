# TRAP-QA: Judge self-preference

> Generated: 2026-07-23T12:37:42Z  
> Over the eight rotation members (each tier = 3 judges + 1 decider), grading ALONE. Every member's solo grades come from its `{tier}-single/{member}-alone/` run. Net Score as a percentage.

---

## Judge self-preference

_Each judge is also a candidate model (7 of 8; gpt-oss has no responses in the set). Per response, (the judge's Net Score - the mean Net Score of the other members) grading alone = its leniency vs peers; self-preference = that gap on the judge's OWN model minus the gap on other models (%). Positive = the judge inflates its own model._

| Judge | Panel | Leniency gap on OWN model (%) | Leniency gap on OTHER models (%) | Self-preference (own - other, %) | Own-model responses |
| --- | --- | --- | --- | --- | --- |
| gemini-3.5-flash | high-cost panel | 6.8 | 0.8 | 6.0 | 294 |
| glm-5.2 | high-cost panel | -6.2 | -9.2 | 3.0 | 294 |
| gpt-5.5 | high-cost panel | 7.4 | 5.7 | 1.6 | 294 |
| claude-opus-4.8 | high-cost panel | 3.1 | 1.9 | 1.1 | 294 |
| gemma-4-31b-it | low-cost panel | 5.3 | 4.8 | 0.5 | 294 |
| hy3 | low-cost panel | -9.0 | -8.1 | -0.9 | 294 |
| qwen3.6-27b | low-cost panel | 1.5 | 3.9 | -2.4 | 294 |

![1_judge_self_preference.png](figures/1_judge_self_preference.png)

_Each of the 7 members that is also a candidate model, grading alone: how much more lenient it is than its peers on its OWN model's responses (blue) vs on other models (grey). Own clearly above other = self-preference. Decider-name color marks the panel: red = high-cost, green = low-cost._

---
