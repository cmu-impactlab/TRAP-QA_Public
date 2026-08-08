"""
significance.py - TRAP-QA standard errors, paired tests, and reweighted agreement
=================================================================================
The statistics of Section 5 and the matching appendices of the paper, computed from the
released grades of the main run, the high-cost Claude-decider jury fusion:

  1. Net Score of every candidate model with its standard error over the questions
     (the error bars of the baseline figure).
  2. Paired bootstrap tests between all pairs of candidate models, Holm-corrected.
     The bootstrap resamples the questions. A per-question difference takes only the values
     -2..+2, so the resampling distribution is computed exactly by convolution: nothing is
     simulated and there is no random seed.
  3. How often the high-cost Claude-decider jury fusion matches the human grade: on the
     validation sample as drawn, which over-samples hard cases, and reweighted to all
     candidate responses.

Output (data/significance/): significance_report.md

Usage:
    python src/significance.py
"""

import json
import math
import os
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

from config import EVALUATED_DIR, NET_SCORE_MAP
from analyze import md_table, norm_grade, round_half_up, slugify

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(_ROOT, "data", "significance")
HUMAN_BUNDLE = os.path.join(_ROOT, "data", "human_evaluation", "result.json")
MAIN_RUN = "high-cost-claude"
ALPHA = 0.05
GRADES = ("correct", "partial", "incorrect")


# -- 1. Net Score and standard error -------------------------------------------

def load_scores() -> pd.DataFrame:
    """Questions x models matrix of per-question scores (+1/0/-1), best model first."""
    path = os.path.join(EVALUATED_DIR, MAIN_RUN, f"graded_{MAIN_RUN}.csv")
    df = pd.read_csv(path, usecols=["ID", "Model", "Decider_Grade"])
    df["Score"] = df["Decider_Grade"].map(lambda g: NET_SCORE_MAP.get(norm_grade(g)))
    if df["Score"].isna().any():
        raise ValueError(f"{int(df['Score'].isna().sum())} responses in {path} have no valid Decider grade.")
    wide = df.pivot(index="ID", columns="Model", values="Score")
    if wide.isna().any().any():
        raise ValueError("Some models lack a grade for some questions, so paired tests are not possible.")
    return wide[wide.mean().sort_values(ascending=False, kind="stable").index]


def net_scores(scores: pd.DataFrame) -> pd.DataFrame:
    n = len(scores)
    return pd.DataFrame({
        "Model": [slugify(m) for m in scores.columns],
        "Net Score (%)": (100 * scores.mean()).to_numpy(),
        "Standard error": (100 * scores.std(ddof=1) / math.sqrt(n)).to_numpy(),
    })


# -- 2. Paired bootstrap tests -------------------------------------------------

def exact_bootstrap_p(diff) -> float:
    """Two-sided p-value of a paired bootstrap on per-question differences in -2..+2.

    Resampling n questions with replacement makes the resampled total a sum of n independent
    draws from the observed differences, so its distribution is their n-fold convolution. The
    p-value is the probability that a resampled total lies at least as far from the observed
    total as zero does."""
    d = np.rint(np.asarray(diff, dtype=float)).astype(int)
    n, observed = len(d), int(d.sum())
    if observed == 0:
        return 1.0
    pmf = np.bincount(d + 2, minlength=5) / n
    size = 4 * n + 1
    width = 1 << math.ceil(math.log2(size))
    dist = np.clip(np.fft.irfft(np.fft.rfft(pmf, width) ** n, width)[:size], 0, None)
    totals = np.arange(size) - 2 * n
    return float(min(1.0, dist[np.abs(totals - observed) >= abs(observed)].sum()))


def holm(p) -> np.ndarray:
    """Holm's step-down adjusted p-values."""
    p = np.asarray(p, dtype=float)
    adjusted, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def paired_tests(scores: pd.DataFrame) -> pd.DataFrame:
    """One row per pair of models, the higher-scoring one first."""
    rows = []
    for (i, a), (j, b) in combinations(enumerate(scores.columns), 2):
        diff = scores[a] - scores[b]
        rows.append({"i": i, "j": j, "Model A": slugify(a), "Model B": slugify(b),
                     "Difference": 100 * diff.mean(), "p": exact_bootstrap_p(diff)})
    tests = pd.DataFrame(rows)
    tests["Holm p"] = holm(tests["p"])
    tests["Significant"] = tests["Holm p"] < ALPHA
    return tests


# -- 3. Agreement with human grades, reweighted --------------------------------

def reweighted_agreement() -> tuple[pd.DataFrame, dict]:
    """Match rate of the high-cost Claude-decider jury fusion with the human grades, by stratum,
    and its weighted mean.

    Strata: its three grades, each split by whether the solo and fused grades of any judge
    differ. The match rate of a stratum in the sample is weighted by its share of all responses."""
    with open(HUMAN_BUNDLE, encoding="utf-8") as f:
        bundle = json.load(f)
    configs = bundle["evaluationConfigurations"]
    solo = {c["model"]: c["key"] for c in configs if c["kind"] == "individual"}
    fused = {c["model"]: c["key"] for c in configs if c["kind"] == "juryFusion"}
    main_key = next(c["key"] for c in configs if c.get("run") == MAIN_RUN)

    def stratum(grades):
        divergent = any(grades[solo[m]] and grades[fused[m]] and grades[solo[m]] != grades[fused[m]] for m in fused)
        return grades[main_key], divergent

    population = Counter(
        stratum({k: norm_grade(g) for k, g in row["evaluationGrades"].items()}) for row in bundle["fullRows"])
    sample, match = Counter(), Counter()
    for item in bundle["humanItems"]:
        grades = {k: norm_grade((s or {}).get("finalGrade", "")) for k, s in item["evaluationSources"].items()}
        s = stratum(grades)
        sample[s] += 1
        match[s] += grades[main_key] == norm_grade(item["humanGrade"])

    total, sampled = sum(population.values()), sum(sample.values())
    weighted = sum(population[s] / total * match[s] / sample[s] for s in population)
    variance = sum((population[s] / total) ** 2 * (r := match[s] / sample[s]) * (1 - r) / sample[s] for s in population)
    one = lambda v: f"{round_half_up(100 * v, 1):.1f}"
    table = pd.DataFrame([
        {"Fused grade": g, "Solo and fused grades": "differ" if d else "agree",
         "All responses": f"{population[g, d]:,}", "Share of all (%)": one(population[g, d] / total),
         "Sampled": sample[g, d], "Share of sample (%)": one(sample[g, d] / sampled),
         "Match with human grade (%)": one(match[g, d] / sample[g, d])}
        for g in GRADES for d in (False, True) if population[g, d]])
    return table, {"responses": total, "sampled": sampled,
                   "divergent": sum(n for (_, d), n in population.items() if d),
                   "divergent_sampled": sum(n for (_, d), n in sample.items() if d),
                   "raw": 100 * sum(match.values()) / sampled,
                   "weighted": 100 * weighted, "se": 100 * math.sqrt(variance)}


# -- Report --------------------------------------------------------------------

def build_report(scores, tests, strata, agreement) -> str:
    one = lambda v: f"{round_half_up(v, 1):.1f}"
    net = net_scores(scores)
    net.insert(0, "#", range(1, len(net) + 1))
    for col in ("Net Score (%)", "Standard error"):
        net[col] = net[col].map(one)
    pairs = tests.drop(columns=["i", "j"]).assign(
        Difference=tests["Difference"].map(one), p=tests["p"].map(lambda v: f"{v:.2g}"),
        Significant=tests["Significant"].map({True: "yes", False: "no"}))
    pairs["Holm p"] = tests["Holm p"].map(lambda v: f"{v:.2g}")
    a = agreement
    return "\n".join([
        "# TRAP-QA: Standard errors, paired tests, and reweighted agreement", "",
        f"> Run: `{MAIN_RUN}` ({len(scores)} questions, {scores.shape[1]} candidate models). Exact calculation, no random seed.",
        "", "---", "", "## Net Score and standard error", "",
        "_Standard error of the mean per-question score (+1 / 0 / -1) over the questions, in percentage points._", "",
        md_table(net), "", "---", "", "## Paired bootstrap tests between models", "",
        f"_{len(tests)} pairs, Holm-corrected. {int(tests['Significant'].sum())} differ significantly at the {ALPHA} level. "
        "Difference = Net Score of A minus Net Score of B, in percentage points._", "",
        md_table(pairs), "", "---", "", "## Agreement of the high-cost Claude-decider jury fusion with human grades", "",
        f"_On the {a['sampled']} sampled responses as drawn: **{one(a['raw'])}%**. Reweighted to all {a['responses']:,} responses: "
        f"**{one(a['weighted'])}%** (standard error {one(a['se'])})._", "",
        f"The validation sample over-represents harder responses: those graded incorrect or partial, and those on which the solo and "
        f"fused grades of at least one of the eight judges differ ({one(100 * a['divergent_sampled'] / a['sampled'])}% of the sample, "
        f"{one(100 * a['divergent'] / a['responses'])}% of all responses). To correct for this, the responses are divided into "
        f"{len(strata)} strata: the three grades of the high-cost Claude-decider jury fusion, each split by whether solo and fused grades "
        "differ. The match rate of each stratum comes from the sample and is weighted by the stratum's share of all responses.", "",
        md_table(strata), ""])


# -- Main ----------------------------------------------------------------------

def main():
    scores = load_scores()
    tests = paired_tests(scores)
    strata, agreement = reweighted_agreement()
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "significance_report.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(build_report(scores, tests, strata, agreement))
    print(f"  {int(tests['Significant'].sum())} of {len(tests)} pairs differ significantly (Holm, {ALPHA})")
    print(f"  fused grade = human grade: {agreement['raw']:.1f}% as drawn, {agreement['weighted']:.1f}% reweighted")
    print(f"  Saved: significance_report.md -> {os.path.relpath(OUT_DIR, _ROOT)}")


if __name__ == "__main__":
    main()
