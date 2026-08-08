"""
analyze.py - TRAP-QA Metrics Aggregator
========================================
Reads a compiled graded_{filename}.csv (which stores GRADES ONLY -- no numbers)
and produces all analysis outputs into the same run directory.

Scoring is applied here from the grades (from config.py):
  - Net Score:        correct +1 / partial 0 / incorrect -1  (config.NET_SCORE_MAP)

The final grade per (question, model) is the Decider grade when available,
otherwise the single judge's grade.

  Outputs (two files, written into the run's folder):
    analysis_{f}.xlsx       - ONE workbook (Summary, Model_Scoreboard, Question_Difficulty,
                              Categories, Judge_Profile, Disagreement,
                              Model_Relationships, Partial_Usage, Judge_Validity,
                              Leaderboard_Rigor, Item_Discrimination)
    analysis_{f}_report.md  - human-readable narrative mirroring the workbook

Usage:
    python src/analyze.py
    python src/analyze.py --file graded_run.csv
"""

import os
import sys
import re
import math
import argparse
from collections import Counter
from itertools import combinations
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP

import textwrap

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")   # headless: write PNGs, never open a window
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    NET_SCORE_MAP, EVALUATED_DIR,
    USE_DECIDER, DECIDER_MODEL,
    DATASET_FILE, COL_ID, COL_PARTIALLY_CORRECT,
)

VALID_GRADES = ("correct", "partial", "incorrect")


# -- Helpers --------------------------------------------------------------------

def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def safe_filename(name: str) -> str:
    return re.sub(r'[^\w\-.]', '_', name)


def slugify(name: str) -> str:
    return str(name).split("/")[-1]


def round_half_up(x, ndigits=None):
    """Round with ties going away from zero (0.5 -> 1, -0.5 -> -1), unlike Python's built-in
    round()/format(), which round half to even. Mirrors round()'s return contract: an int when
    ndigits is omitted, otherwise a float rounded to `ndigits` decimals. Non-finite or
    non-numeric values pass through unchanged."""
    try:
        xf = float(x)
        if not math.isfinite(xf):
            return x
    except (TypeError, ValueError):
        return x
    q = Decimal(1) if ndigits is None else Decimal(1).scaleb(-ndigits)   # 10**-ndigits
    r = Decimal(repr(xf)).quantize(q, rounding=ROUND_HALF_UP)
    return int(r) if ndigits is None else float(r)


def hufmt(ndigits: int):
    """A matplotlib bar_label `fmt` callable that formats each value with half-up rounding
    (matplotlib's printf `fmt` re-rounds the raw float half-to-even, undoing round_half_up)."""
    return lambda v: f"{round_half_up(v, ndigits):.{ndigits}f}"


def hu_round(df: pd.DataFrame, ndigits: int) -> pd.DataFrame:
    """Elementwise half-up rounding of a numeric DataFrame, so seaborn heatmap annotations
    (which format the raw values half-to-even) display the half-up value."""
    return df.apply(lambda col: col.map(lambda v: round_half_up(v, ndigits)))


def md_table(df: pd.DataFrame, index: bool = False) -> str:
    """Render a DataFrame as a GitHub markdown table (no 'tabulate' dependency)."""
    if df is None or len(df) == 0:
        return "_(none)_"
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    out = ["| " + " | ".join(cols) + " |",
           "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in d.iterrows():
        out.append("| " + " | ".join(str(row[c]) for c in d.columns) + " |")
    return "\n".join(out)


# Plain-language explanation of each advanced metric (shared by the workbook + report).
# The researchers are not statisticians, so every such table is prefaced with these.
EXPLAIN = {
    "irr": [
        "How much the judges agree AFTER removing agreement expected by chance (raw agreement is inflated because judges can match by luck).",
        "Fleiss' kappa and Krippendorff's alpha summarize all judges at once; Cohen's kappa is per judge pair.",
        "Scale: <0 none, 0-.2 slight, .2-.4 fair, .4-.6 moderate, .6-.8 substantial, .8-1 almost perfect. Higher = the rubric is applied consistently.",
    ],
    "splits": [
        "Looks ONLY at responses where the judges did not all agree, to see how the decider resolves conflicts.",
        "'Decider agrees on split rows' = share of split rows where that judge's grade matched the decider's -> whom the decider sides with most.",
        "'Stricter / more lenient' = whether the decider's grade sat below / above the judges' mean Net Score on those split rows.",
    ],
    "ci": [
        "Error bars on the leaderboard. With only ~n questions a model's measured Net Score is an estimate; the 95% interval is where the true score plausibly lies.",
        "If two models' intervals OVERLAP, the gap between them is within noise and their ranking is not reliable.",
        "A 2000-sample bootstrap over the questions gives the 95% interval on each model's Net Score.",
    ],
    "mcnemar": [
        "Tests whether two models really differ or it is just noise, using ONLY the questions where they disagree (one right, one wrong).",
        "b = higher-model-only correct, c = lower-model-only correct. A lopsided split (small p) = a real difference; p >= 0.05 = indistinguishable.",
        "We test ADJACENT leaderboard ranks (the closest, hardest-to-separate pairs); the matrix gives every pair's p-value.",
    ],
    "discrimination": [
        "Does a question separate higher-performing models from lower-performing ones? We correlate per-model correctness on the question with each model's overall ability.",
        "Positive = higher-performing models catch the trap and lower-performing ones fall for it (the question separates by ability). Near 0 = uninformative. NEGATIVE = lower-performing models pass while higher-performing ones fail -> a sign the higher-performing models OVERTHINK the question.",
        "Undefined for questions every model passes or every model fails (no variation to correlate).",
    ],
}


def explain(key: str) -> pd.DataFrame:
    """One-column table of the plain-language explanation, to head a sheet block."""
    return pd.DataFrame({"About this metric": EXPLAIN[key]})


def judge_grade_columns(df: pd.DataFrame) -> list:
    cols = [c for c in df.columns if re.match(r"^Judge\d+_Grade$", c)]
    return sorted(cols, key=lambda c: int(re.search(r"\d+", c).group()))


def norm_grade(value) -> str:
    g = str(value).strip().lower()
    return g if g in VALID_GRADES else ""


def attach_scores(df: pd.DataFrame):
    """Add Final_Grade plus Net_Score (+1/0/-1) per response."""
    jcols = judge_grade_columns(df)
    has_decider = USE_DECIDER and "Decider_Grade" in df.columns

    def final_grade(row):
        if has_decider:
            dg = norm_grade(row.get("Decider_Grade", ""))
            if dg:
                return dg
        # No decider: the single-judge grade (the only no-decider config in use).
        return norm_grade(row[jcols[0]]) if jcols else ""

    df = df.copy()
    df["Final_Grade"] = df.apply(final_grade, axis=1)
    df["Net_Score"]   = df["Final_Grade"].map(NET_SCORE_MAP)
    decider_used = bool(has_decider and df["Decider_Grade"].map(norm_grade).ne("").any())
    return df, jcols, decider_used


def select_graded_file(specified: str = None) -> str:
    all_files = []
    for root, _, filenames in os.walk(EVALUATED_DIR):
        for f in filenames:
            if f.startswith("graded_") and f.endswith(".csv") and "progress" not in f:
                all_files.append(os.path.join(root, f))

    if not all_files:
        print(f"ERROR: No graded CSV files found in {EVALUATED_DIR}/")
        sys.exit(1)

    if specified:
        if os.path.exists(specified):
            return os.path.abspath(specified)
        match = [f for f in all_files
                 if os.path.basename(f) == specified or os.path.basename(f).startswith(specified)]
        if match:
            return match[0]
        print(f"ERROR: File '{specified}' not found.")
        sys.exit(1)

    all_files.sort(key=lambda f: os.path.getmtime(f), reverse=True)
    print("\n" + "=" * 50)
    print("SELECT GRADED FILE TO ANALYZE")
    print("=" * 50)
    for i, f in enumerate(all_files, 1):
        tag = "  (most recent)" if i == 1 else ""
        print(f"  {i}: {os.path.relpath(f, EVALUATED_DIR)}{tag}")
    choice = input("\nEnter number (Enter for most recent, 'q' to quit): ").strip().lower()
    if choice in ("q", "quit", "exit"):
        sys.exit(0)
    if choice == "":
        return all_files[0]
    if choice.isdigit() and 1 <= int(choice) <= len(all_files):
        return all_files[int(choice) - 1]
    print("Invalid selection.")
    sys.exit(1)


# -- Analysis functions ---------------------------------------------------------

def _grade_counts(series) -> tuple:
    g = series.map(norm_grade)
    return (int((g == "correct").sum()),
            int((g == "partial").sum()),
            int((g == "incorrect").sum()))


def compute_scoreboard(df: pd.DataFrame, models: list, n_questions: int) -> pd.DataFrame:
    """Leaderboard ranked by Net Score.

    Net Score = correct +1, incorrect -1, partial 0, averaged across questions and presented
    as a percentage. Read directly, a
    model's Net Score is its trap-catch rate minus its fooled rate; a wrong answer is a real
    penalty, not just a missed point."""
    rows = []
    for model in models:
        mdf = df[df["Model"] == model]
        graded = mdf[mdf["Final_Grade"].isin(VALID_GRADES)]
        n = len(graded)
        nc, npar, ni = _grade_counts(graded["Final_Grade"])
        net = float(graded["Net_Score"].mean()) if n else None
        rows.append({
            "Model":            model,
            "Net Score (%)": round_half_up(100 * net, 1) if net is not None else None,
            "Number Correct":   nc,
            "Number Partial":   npar,
            "Number Incorrect": ni,
            "Responses Graded": n,
        })
    sb = pd.DataFrame(rows).sort_values(
        "Net Score (%)", ascending=False
    ).reset_index(drop=True)
    sb.index = sb["Net Score (%)"].rank(ascending=False, method="min").astype("Int64")
    sb.index.name = "Rank"
    return sb


def compute_distributions(df: pd.DataFrame, models: list) -> pd.DataFrame:
    rows = []
    for model in models:
        graded = df[(df["Model"] == model) & (df["Final_Grade"].isin(VALID_GRADES))]
        n = len(graded)
        if n == 0:
            continue
        nc, npar, ni = _grade_counts(graded["Final_Grade"])
        rows.append({
            "Model":       model,
            "Number Correct":     nc,  "Percent Correct": f"{round_half_up(100*nc/n, 1):.1f}%",
            "Number Partial":     npar, "Percent Partial": f"{round_half_up(100*npar/n, 1):.1f}%",
            "Number Incorrect":       ni,  "Percent Incorrect":   f"{round_half_up(100*ni/n, 1):.1f}%",
            "Total Graded":       n,
        })
    return pd.DataFrame(rows)


def compute_category(df: pd.DataFrame, models: list) -> pd.DataFrame:
    """Per (model, category) Net Score + grade counts."""
    if "Category" not in df.columns:
        return pd.DataFrame()
    rows = []
    for model in models:
        mdf = df[(df["Model"] == model) & (df["Final_Grade"].isin(VALID_GRADES))]
        mdf = mdf[mdf["Category"].astype(str).str.strip() != ""]
        for cat, cdf in mdf.groupby("Category"):
            n = len(cdf)
            if n == 0:
                continue
            nc, npar, ni = _grade_counts(cdf["Final_Grade"])
            rows.append({
                "Model":        model,
                "Category":     cat,
                "Questions":    n,
                "Net Score (%)": round_half_up(100 * float(cdf["Net_Score"].mean()), 1),
                "Number Correct":      nc,
                "Number Partial":      npar,
                "Number Incorrect":        ni,
                "Percent Correct":  f"{round_half_up(100*nc/n, 1):.1f}%",
            })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["Category", "Model"]).reset_index(drop=True)


def compute_category_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-category difficulty (which trap types are hardest): the mean Net Score over every
    graded response in the category -- one response = one model on one question."""
    if "Category" not in df.columns:
        return pd.DataFrame()
    graded = df[(df["Final_Grade"].isin(VALID_GRADES)) &
                (df["Category"].astype(str).str.strip() != "")]
    if graded.empty:
        return pd.DataFrame()
    rows = []
    for cat, cdf in graded.groupby("Category"):
        n = len(cdf)
        nc, npar, ni = _grade_counts(cdf["Final_Grade"])
        rows.append({
            "Category":       cat,
            "Number of Questions":    cdf["ID"].nunique(),
            "Graded Responses": n,
            "Net Score (%)":   round_half_up(100 * float(cdf["Net_Score"].mean()), 1),
            "Percent Correct":    f"{round_half_up(100*nc/n, 1):.1f}%",
            "Percent Incorrect":      f"{round_half_up(100*ni/n, 1):.1f}%",
        })
    return pd.DataFrame(rows).sort_values("Net Score (%)", ascending=True).reset_index(drop=True)


def compute_disagreement(df: pd.DataFrame, jcols: list):
    """Where do the judges split (assign more than one distinct grade for the same
    response)? Returns an overall summary plus a per-model and per-category breakdown
    (a statistic -- the raw per-response grades live in the graded CSV / viewer)."""
    if len(jcols) < 2:
        return {}, pd.DataFrame()

    def split(row):
        grades = [g for g in (norm_grade(row[c]) for c in jcols) if g and g != "error"]
        return (len(set(grades)) > 1) if len(grades) >= 2 else None

    flags = df.apply(split, axis=1)
    valid = flags.dropna()
    total = int(len(valid))
    n_dis = int(valid.sum())
    overview = {
        "total":            total,
        "disagreements":    n_dis,
        "disagreement_pct": round_half_up(100 * n_dis / total, 1) if total else 0.0,
        "full_agreement":   total - n_dis,
    }

    tmp = df.assign(_split=flags).dropna(subset=["_split"])
    rows = []
    for model, g in tmp.groupby("Model"):
        t = len(g); d = int(g["_split"].sum())
        rows.append({"Model or Category": slugify(model), "Group Type": "model",
                     "Responses": t, "Disagreements": d,
                     "Disagreement Percent": round_half_up(100 * d / t, 1)})
    if "Category" in df.columns:
        cg = tmp[tmp["Category"].astype(str).str.strip() != ""]
        for cat, g in cg.groupby("Category"):
            t = len(g); d = int(g["_split"].sum())
            rows.append({"Model or Category": cat, "Group Type": "category",
                         "Responses": t, "Disagreements": d,
                         "Disagreement Percent": round_half_up(100 * d / t, 1)})
    breakdown = (pd.DataFrame(rows)
                 .sort_values(["Group Type", "Disagreement Percent"], ascending=[True, False])
                 .reset_index(drop=True))
    return overview, breakdown


def compute_disagreement_distribution(df: pd.DataFrame, jcols: list) -> pd.DataFrame:
    """Distribution across questions of how many of a question's model responses drew
    a judge split -- an aggregated histogram (one row per count, not per question)."""
    if len(jcols) < 2:
        return pd.DataFrame()

    def split(row):
        grades = [g for g in (norm_grade(row[c]) for c in jcols) if g and g != "error"]
        return (len(set(grades)) > 1) if len(grades) >= 2 else None

    flagged = df.assign(_split=df.apply(split, axis=1)).dropna(subset=["_split"])
    if flagged.empty:
        return pd.DataFrame()
    per_q = flagged.groupby("ID")["_split"].sum().astype(int)   # disagreeing responses per question
    total_q = int(per_q.size)
    hist = Counter(per_q.tolist())
    return pd.DataFrame([
        {"Responses In Disagreement": k,
         "Number of Questions":       int(hist.get(k, 0)),
         "Percent of Questions":      round_half_up(100 * hist.get(k, 0) / total_q, 1)}
        for k in range(int(per_q.max()) + 1)
    ])


def compute_judge_pair_agreement(df: pd.DataFrame, jcols: list) -> pd.DataFrame:
    """Inter-judge agreement statistic: for each PAIR of judges, the share of
    (question, model) responses where they assigned the same grade. This is a
    summary statistic -- the raw per-response grades live in the graded CSV."""
    if len(jcols) < 2:
        return pd.DataFrame()

    def jname(c):
        mc = c.replace("_Grade", "_Model")
        return slugify(df[mc].dropna().iloc[0]) if mc in df.columns and df[mc].notna().any() else c

    rows = []
    for a, b in combinations(jcols, 2):
        ga, gb = df[a].map(norm_grade), df[b].map(norm_grade)
        mask = (ga != "") & (gb != "")
        n = int(mask.sum())
        if not n:
            continue
        same = int((ga[mask] == gb[mask]).sum())
        rows.append({
            "Judge A":            jname(a),
            "Judge B":            jname(b),
            "Responses Compared": n,
            "Same Grade":         same,
            "Agreement Percent":  round_half_up(100 * same / n, 1),
        })
    return pd.DataFrame(rows)


def compute_judge_profile(df: pd.DataFrame, jcols: list, decider_used: bool) -> pd.DataFrame:
    """Per-judge leniency (grade mix) and how often each judge matches the final decision."""
    rows = []
    for c in jcols:
        model_col = c.replace("_Grade", "_Model")
        judge_name = df[model_col].dropna().iloc[0] if model_col in df.columns and df[model_col].notna().any() else c
        grades = df[c].map(norm_grade)
        valid = grades[grades != ""]
        n = len(valid)
        if n == 0:
            continue
        nc, npar, ni = _grade_counts(valid)
        agree_final = int((valid.index.map(lambda i: grades[i]) == df.loc[valid.index, "Final_Grade"]).sum())
        rows.append({
            "Judge":          slugify(judge_name),
            "Responses Graded":              n,
            "Percent Correct":    f"{round_half_up(100*nc/n, 1):.1f}%",
            "Percent Partial":    f"{round_half_up(100*npar/n, 1):.1f}%",
            "Percent Incorrect":      f"{round_half_up(100*ni/n, 1):.1f}%",
            "Mean Net Score":  round_half_up(float(valid.map(NET_SCORE_MAP).mean()), 4),
            "Percent Agreeing With Final Grade": f"{round_half_up(100*agree_final/n, 1):.1f}%",
        })
    return pd.DataFrame(rows)


def compute_model_correlation(df: pd.DataFrame, models: list) -> pd.DataFrame:
    pivot = df.pivot_table(index="ID", columns="Model", values="Net_Score")
    pivot = pivot.reindex(columns=models)
    return pivot.corr(method="pearson").round(4)


# -- C.ii: ceiling / floor / saturation ----------------------------------------

def compute_saturation(df: pd.DataFrame, models: list):
    """Distribution of how many models get each question correct, plus how many
    questions every model passes (ceiling) or every model fails (floor)."""
    n_models = len(models)
    per_q = []  # (qid, n_correct, n_graded)
    for qid, g in df.groupby("ID"):
        graded = g[g["Final_Grade"].isin(VALID_GRADES)]
        if graded.empty:
            continue
        nc = int((graded["Final_Grade"] == "correct").sum())
        per_q.append((int(qid), nc, len(graded)))
    if not per_q:
        return pd.DataFrame(), {}

    total = len(per_q)
    all_correct = sorted(qid for qid, nc, ng in per_q if nc == ng)
    all_wrong   = sorted(qid for qid, nc, ng in per_q if nc == 0)
    hist = Counter(nc for _, nc, _ in per_q)
    hist_df = pd.DataFrame([
        {"Models Correct": k, "Number of Questions": hist.get(k, 0),
         "Percent of Questions": f"{round_half_up(100 * hist.get(k, 0) / total, 1):.1f}%"}
        for k in range(n_models + 1)
    ])
    summary = {
        "total": total,
        "ceiling": len(all_correct),         # every model correct (saturated / too easy)
        "floor": len(all_wrong),             # every model wrong (universal blind spot)
        "discriminating": total - len(all_correct) - len(all_wrong),
        "ceiling_ids": all_correct,
        "floor_ids": all_wrong,
    }
    return hist_df, summary


def saturation_bands(sat_hist: pd.DataFrame, n_models: int) -> pd.DataFrame:
    """Group the per-count "how many models got each question fully correct" histogram into six
    bands: None {0}, the middle counts (1..N-1) split into chunks of four, All {N}. For N=15
    these are 0 / 1-4 / 5-8 / 9-12 / 13-14 / 15."""
    if sat_hist is None or sat_hist.empty or not n_models:
        return pd.DataFrame()
    cnt = {int(k): int(v) for k, v in zip(sat_hist["Models Correct"], sat_hist["Number of Questions"])}
    N = int(n_models)
    def label(lo, hi):
        return str(lo) if lo == hi else f"{lo}-{hi}"
    # Middle counts 1..N-1 split into chunks of four; N=15 -> 1-4/5-8/9-12/13-14.
    mids, lo = [], 1
    while lo <= N - 1:
        hi = min(lo + 3, N - 1)
        mids.append((lo, hi)); lo = hi + 1
    edges = [(0, 0)] + mids + [(N, N)]
    bands = []
    for i, (lo, hi) in enumerate(edges):
        nm = f"None ({label(lo, hi)})" if i == 0 else \
            f"All ({label(lo, hi)})" if i == len(edges) - 1 else label(lo, hi)
        bands.append((nm, range(lo, hi + 1)))
    total = sum(cnt.values())
    rows = []
    for name, rng in bands:
        n = sum(cnt.get(k, 0) for k in rng)
        rows.append({
            "Models correct (band)": name,
            "Number of Questions": n,
            "Percent of Questions": round_half_up(100 * n / total, 1) if total else 0.0,
        })
    return pd.DataFrame(rows)


# -- D.ii: category strengths / weaknesses -------------------------------------

def compute_category_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Model x category Net Score (%) matrix."""
    if "Category" not in df.columns:
        return pd.DataFrame()
    g = df[(df["Final_Grade"].isin(VALID_GRADES)) & (df["Category"].astype(str).str.strip() != "")]
    if g.empty:
        return pd.DataFrame()
    mat = g.pivot_table(index="Model", columns="Category", values="Net_Score", aggfunc="mean")
    mat = (mat * 100).round(1)
    mat.index = [slugify(m) for m in mat.index]
    return mat


def category_concordance(matrix: pd.DataFrame):
    """Mean pairwise Spearman of per-category Net Score across models -> do models
    agree on which categories are hardest? (1 = perfect agreement)."""
    m = matrix.dropna(axis=1)  # categories all models share
    if m.shape[0] < 2 or m.shape[1] < 3:
        return None
    vals = []
    for a, b in combinations(range(m.shape[0]), 2):
        rho, _ = stats.spearmanr(m.iloc[a].values, m.iloc[b].values)
        if rho == rho:  # not NaN
            vals.append(rho)
    return round_half_up(sum(vals) / len(vals), 3) if vals else None


# -- E.ii: partial-tier utilization --------------------------------------------

def compute_partial_usage(df: pd.DataFrame, models: list, dataset_path: str = None):
    """How often the 'partial' grade is used, per model and per category; and (if the
    dataset is available) whether partials only land on questions that define a
    partial rubric."""
    g = df[df["Final_Grade"].isin(VALID_GRADES)]
    def fail_share(npar, ninc):
        # Partial as a share of all failures (non-correct grades): partial / (partial + incorrect).
        fails = npar + ninc
        return f"{round_half_up(100 * npar / fails, 1):.1f}%" if fails else "N/A"
    rows = []
    for model in models:
        mg = g[g["Model"] == model]
        n = len(mg)
        if not n:
            continue
        npar = int((mg["Final_Grade"] == "partial").sum())
        ninc = int((mg["Final_Grade"] == "incorrect").sum())
        rows.append({"Model or Category": slugify(model), "Group Type": "model", "Responses Graded": n,
                     "Number Partial": npar, "Percent Partial": f"{round_half_up(100 * npar / n, 1):.1f}%",
                     "Partial Share of Failures": fail_share(npar, ninc)})
    if "Category" in df.columns:
        cg = g[g["Category"].astype(str).str.strip() != ""]
        for cat, cdf in cg.groupby("Category"):
            n = len(cdf)
            npar = int((cdf["Final_Grade"] == "partial").sum())
            ninc = int((cdf["Final_Grade"] == "incorrect").sum())
            rows.append({"Model or Category": cat, "Group Type": "category", "Responses Graded": n,
                         "Number Partial": npar, "Percent Partial": f"{round_half_up(100 * npar / n, 1):.1f}%",
                         "Partial Share of Failures": fail_share(npar, ninc)})
    usage_df = pd.DataFrame(rows)

    # -- Partial-RUBRIC coverage (the headline partial metric) -----------------
    # How many questions actually define a Partially Correct rubric, and of those how
    # many had a partial grade used somewhere in their graded responses.
    run_qids = set(int(x) for x in g["ID"].unique())
    n_questions = len(run_qids)
    partial_qids = set(int(x) for x in g[g["Final_Grade"] == "partial"]["ID"].unique())
    summary = {
        "n_questions": n_questions,
        # Failure counts: of every failure (partial + incorrect), what share is a
        # partial (soft miss) rather than a hard miss.
        "n_partial":   int((g["Final_Grade"] == "partial").sum()),
        "n_incorrect": int((g["Final_Grade"] == "incorrect").sum()),
    }

    if dataset_path and os.path.exists(dataset_path):
        try:
            ds = pd.read_excel(dataset_path)
            pcol = next((c for c in ds.columns
                         if str(c).strip().lower() == COL_PARTIALLY_CORRECT.lower()), None)
            if pcol and COL_ID in ds.columns:
                defined = {
                    int(r[COL_ID]) for _, r in ds.iterrows()
                    if pd.notna(r[COL_ID]) and pd.notna(r.get(pcol)) and str(r.get(pcol)).strip()
                } & run_qids
                used = partial_qids & defined
                summary["partial_defined_questions"] = len(defined)
                summary["partial_defined_pct"] = (f"{round_half_up(100 * len(defined) / n_questions, 1):.1f}%"
                                                  if n_questions else "N/A")
                summary["defined_with_partial_used"] = len(used)
                summary["defined_with_partial_used_pct"] = (f"{round_half_up(100 * len(used) / len(defined), 1):.1f}%"
                                                            if defined else "N/A")
                summary["partial_on_binary_questions"] = sorted(partial_qids - defined)
        except Exception:
            pass
    return usage_df, summary


# -- Headline summary + difficulty distribution --------------------------------

def compute_summary(scoreboard, category_summary, disagree_overview,
                    partial_summary, n_questions, n_models) -> pd.DataFrame:
    """At-a-glance headline numbers for the run."""
    rows = []
    def add(metric, value):
        rows.append({"Metric": metric, "Value": value})

    add("Questions", n_questions)
    add("Candidate models", n_models)
    net_col = next((c for c in scoreboard.columns if c.startswith("Net Score")), None) if not scoreboard.empty else None
    if net_col:
        add("Mean Net Score across models", f"{round_half_up(scoreboard[net_col].mean(), 1):.1f}")
        top, bot = scoreboard.iloc[0], scoreboard.iloc[-1]
        add("Best model (Net Score)",  f"{top['Model']} ({top[net_col]})")
        add("Worst model (Net Score)", f"{bot['Model']} ({bot[net_col]})")
    if category_summary is not None and not category_summary.empty:
        cnet = next((c for c in category_summary.columns if c.startswith("Net Score")), None)
        if cnet:
            h = category_summary.iloc[0]
            add("Hardest category (Net Score)", f"{h['Category']} ({h[cnet]})")
    if disagree_overview and disagree_overview.get("total"):
        o = disagree_overview
        add("Inter-judge disagreement", f"{o['disagreements']} / {o['total']} ({o['disagreement_pct']}%)")
    if partial_summary and "partial_defined_questions" in partial_summary:
        p = partial_summary
        add("Questions with a partial rubric defined",
            f"{p['partial_defined_questions']} / {p['n_questions']} ({p['partial_defined_pct']})")
        add("...of those, used a partial grade",
            f"{p['defined_with_partial_used']} / {p['partial_defined_questions']} ({p['defined_with_partial_used_pct']})")
    return pd.DataFrame(rows)


# ==============================================================================
# Advanced statistics (roadmap items A / B / C / E, grades-only)
# Each compute_* returns plain tables; the plain-language explanation of what the
# metric means lives with the sheet/report wiring (EXPLAIN dict below).
# ==============================================================================

def _correct_matrix(df: pd.DataFrame, models: list) -> pd.DataFrame:
    """questions x models matrix of binary FULLY-CORRECT outcome (1/0), NaN if not
    graded. 'Correct' here = final grade 'correct' (the strict pass criterion the
    significance/discrimination stats need a binary for)."""
    g = df[df["Final_Grade"].isin(VALID_GRADES)].copy()
    g["ok"] = (g["Final_Grade"] == "correct").astype(float)
    return g.pivot_table(index="ID", columns="Model", values="ok", aggfunc="first").reindex(columns=models)


# -- A.ii: chance-corrected inter-rater reliability ----------------------------

def _fleiss_kappa(grade_lists) -> float:
    """Fleiss' kappa for items each rated by the SAME number of raters."""
    counts = []
    for gl in grade_lists:
        gl = [g for g in (norm_grade(x) for x in gl) if g]
        if len(gl) != len(grade_lists[0]) or not gl:
            continue
        counts.append([sum(1 for g in gl if g == cat) for cat in VALID_GRADES])
    counts = [c for c in counts if sum(c) == len(grade_lists[0])]
    if len(counts) < 2:
        return float("nan")
    counts = np.array(counts, dtype=float)
    N, nraters = counts.shape[0], counts.sum(axis=1)[0]
    p_j = counts.sum(axis=0) / (N * nraters)
    P_i = (np.square(counts).sum(axis=1) - nraters) / (nraters * (nraters - 1))
    Pbar, PbarE = P_i.mean(), np.square(p_j).sum()
    return float((Pbar - PbarE) / (1 - PbarE)) if (1 - PbarE) > 1e-12 else float("nan")


def _cohen_kappa(a, b) -> float:
    """Cohen's kappa between two raters over paired nominal labels."""
    pairs = [(x, y) for x, y in zip(a, b) if norm_grade(x) and norm_grade(y)]
    if len(pairs) < 2:
        return float("nan")
    xs = [norm_grade(x) for x, _ in pairs]
    ys = [norm_grade(y) for _, y in pairs]
    n = len(pairs)
    po = sum(1 for x, y in zip(xs, ys) if x == y) / n
    pe = sum((xs.count(c) / n) * (ys.count(c) / n) for c in VALID_GRADES)
    return float((po - pe) / (1 - pe)) if (1 - pe) > 1e-12 else float("nan")


def _krippendorff_alpha(grade_lists) -> float:
    """Krippendorff's alpha (nominal metric) from per-item rating lists."""
    idx = {c: i for i, c in enumerate(VALID_GRADES)}
    k = len(VALID_GRADES)
    o = np.zeros((k, k))
    for gl in grade_lists:
        vals = [idx[norm_grade(x)] for x in gl if norm_grade(x)]
        m = len(vals)
        if m < 2:
            continue
        for i in range(m):
            for j in range(m):
                if i != j:
                    o[vals[i], vals[j]] += 1.0 / (m - 1)
    n = o.sum()
    if n < 2:
        return float("nan")
    n_c = o.sum(axis=1)
    off_diag = n - np.trace(o)
    denom = n * n - np.square(n_c).sum()
    return float(1 - (n - 1) * off_diag / denom) if denom > 1e-12 else float("nan")


def compute_irr(df: pd.DataFrame, jcols: list) -> pd.DataFrame:
    """Chance-corrected agreement among the judges. Raw agreement is inflated because
    judges could match by luck; these coefficients subtract the agreement expected by
    chance. Rule of thumb: <0 none, 0-.2 slight, .2-.4 fair, .4-.6 moderate,
    .6-.8 substantial, .8-1 almost perfect."""
    if len(jcols) < 2:
        return pd.DataFrame()
    grade_lists = [[r[c] for c in jcols] for _, r in df.iterrows()]
    rows = [
        {"Coefficient": "Fleiss' kappa (all judges together)", "Value": round_half_up(_fleiss_kappa(grade_lists), 3)},
        {"Coefficient": "Krippendorff's alpha (nominal)",       "Value": round_half_up(_krippendorff_alpha(grade_lists), 3)},
    ]
    for a, b in combinations(jcols, 2):
        ja = slugify(df[a.replace("_Grade", "_Model")].dropna().iloc[0]) if a.replace("_Grade", "_Model") in df.columns else a
        jb = slugify(df[b.replace("_Grade", "_Model")].dropna().iloc[0]) if b.replace("_Grade", "_Model") in df.columns else b
        rows.append({"Coefficient": f"Cohen's kappa: {ja} vs {jb}",
                     "Value": round_half_up(_cohen_kappa(df[a], df[b]), 3)})
    return pd.DataFrame(rows)


# -- A.iii: decider behaviour on split (disagreed) decisions -------------------

def compute_decider_on_splits(df: pd.DataFrame, jcols: list) -> dict:
    """When the judges do NOT unanimously agree, whom does the decider side with, and
    does it lean strict or lenient? Only split rows are considered."""
    if not (USE_DECIDER and "Decider_Grade" in df.columns) or len(jcols) < 2:
        return {}
    jmodels = {c: (slugify(df[c.replace('_Grade', '_Model')].dropna().iloc[0])
                   if c.replace('_Grade', '_Model') in df.columns else c) for c in jcols}
    agree_counts = {c: [0, 0] for c in jcols}  # judge -> [agreed_with_decider, comparable]
    lean = Counter()
    splits = 0
    for _, r in df.iterrows():
        grades = [norm_grade(r[c]) for c in jcols]
        valid = [g for g in grades if g]
        dg = norm_grade(r.get("Decider_Grade", ""))
        if len(valid) < 2 or len(set(valid)) < 2 or not dg:
            continue  # unanimous or ungraded -> not a split
        splits += 1
        jmean = float(np.mean([NET_SCORE_MAP[g] for g in valid]))
        lean["stricter" if NET_SCORE_MAP[dg] < jmean else
             "more_lenient" if NET_SCORE_MAP[dg] > jmean else "matched_mean"] += 1
        for c, g in zip(jcols, grades):
            if g:
                agree_counts[c][1] += 1
                if g == dg:
                    agree_counts[c][0] += 1
    if not splits:
        return {}
    align = pd.DataFrame([
        {"Judge": jmodels[c],
         "Decider agrees on split rows": f"{a}/{b}",
         "Percent": round_half_up(100 * a / b, 1) if b else float("nan")}
        for c, (a, b) in agree_counts.items()
    ]).sort_values("Percent", ascending=False).reset_index(drop=True)
    lean_df = pd.DataFrame([
        {"On split rows the decider is": k.replace("_", " "),
         "Count": lean.get(k, 0),
         "Percent": round_half_up(100 * lean.get(k, 0) / splits, 1)}
        for k in ("stricter", "more_lenient", "matched_mean")
    ])
    return {"splits": splits, "alignment": align, "lean": lean_df}


# -- B.i: confidence intervals on the leaderboard ------------------------------

def compute_leaderboard_ci(df: pd.DataFrame, models: list) -> pd.DataFrame:
    """Each model's Net Score with a bootstrap 95% confidence interval -- the band the
    true score plausibly sits in given only ~n questions. Overlapping bands between two
    models mean their gap is within noise."""
    rng = np.random.default_rng(0)  # fixed seed -> reproducible bands
    g = df[df["Final_Grade"].isin(VALID_GRADES)]
    rows = []
    for m in models:
        mg = g[g["Model"] == m]
        n = len(mg)
        if not n:
            continue
        nets = mg["Net_Score"].to_numpy(dtype=float)
        boot = [rng.choice(nets, size=n, replace=True).mean() for _ in range(2000)]
        rows.append({
            "Model": slugify(m),
            "Net Score (%)": round_half_up(100 * nets.mean(), 1),
            "95% CI Low": round_half_up(100 * float(np.percentile(boot, 2.5)), 1),
            "95% CI High": round_half_up(100 * float(np.percentile(boot, 97.5)), 1),
            "Questions": n,
        })
    return pd.DataFrame(rows).sort_values("Net Score (%)", ascending=False).reset_index(drop=True)


# -- B.ii: pairwise significance (McNemar) -------------------------------------

def compute_pairwise_significance(df: pd.DataFrame, models: list) -> dict:
    """Can two models' scores be told apart, or is the gap noise? McNemar's test looks
    only at the questions where the two DISAGREE (one right, one wrong): b = A-right/
    B-wrong, c = A-wrong/B-right; a lopsided split (small p) means a real difference.
    We test adjacent leaderboard ranks -- the hardest pairs to separate."""
    cm = _correct_matrix(df, models)
    # order models by fully-correct rate (their leaderboard order for this test)
    order = sorted([m for m in models if m in cm.columns],
                   key=lambda m: cm[m].mean(skipna=True), reverse=True)

    def mcnemar_p(m1, m2):
        both = cm[[m1, m2]].dropna()
        b = int(((both[m1] == 1) & (both[m2] == 0)).sum())
        c = int(((both[m1] == 0) & (both[m2] == 1)).sum())
        if b + c == 0:
            return b, c, 1.0
        p = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)
        return b, c, min(1.0, p)

    adj = []
    for i in range(len(order) - 1):
        m1, m2 = order[i], order[i + 1]
        b, c, p = mcnemar_p(m1, m2)
        adj.append({
            "Rank": f"{i+1} vs {i+2}",
            "Higher model": slugify(m1), "Lower model": slugify(m2),
            "Higher-only correct (b)": b, "Lower-only correct (c)": c,
            "p-value": round_half_up(p, 4),
            "Distinguishable (p<0.05)": "yes" if p < 0.05 else "no",
        })
    adj_df = pd.DataFrame(adj)
    # full p-value matrix
    labels = [slugify(m) for m in order]
    pmat = pd.DataFrame(index=labels, columns=labels, dtype=float)
    for i, mi in enumerate(order):
        for j, mj in enumerate(order):
            pmat.iloc[i, j] = 0.0 if i == j else round_half_up(mcnemar_p(mi, mj)[2], 4)
    return {"adjacent": adj_df, "matrix": pmat}


# -- C.i: item discrimination (point-biserial) ---------------------------------

def compute_item_discrimination(df: pd.DataFrame, models: list) -> dict:
    """Does each question separate higher-performing models from lower-performing ones? For a question we
    correlate per-model correctness (right/wrong) with each model's OVERALL ability
    (its mean Net Score). Positive = higher-performing models catch the trap and lower-performing ones fall for
    it (separates by ability); near zero = uninformative; NEGATIVE = lower-performing models pass while
    higher-performing ones fail -- a sign the higher-performing models overthink the question."""
    cm = _correct_matrix(df, models)
    net = df[df["Final_Grade"].isin(VALID_GRADES)].groupby("Model")["Net_Score"].mean()
    ability = np.array([net.get(m, np.nan) for m in models], dtype=float)
    rows = []
    for qid, r in cm.iterrows():
        x = r.reindex(models).to_numpy(dtype=float)
        mask = ~np.isnan(x) & ~np.isnan(ability)
        if mask.sum() < 3 or len(set(x[mask])) < 2:
            rpb = float("nan")   # all pass or all fail -> undefined/uninformative
        else:
            rpb = float(np.corrcoef(x[mask], ability[mask])[0, 1])
        rows.append({"ID": int(qid), "Discrimination (point-biserial)":
                     round_half_up(rpb, 3) if rpb == rpb else None,
                     "Models correct": int(np.nansum(x))})
    disc = pd.DataFrame(rows)
    defined = disc["Discrimination (point-biserial)"].dropna()
    summary = {
        "questions_scored": int(len(defined)),
        "mean": round_half_up(float(defined.mean()), 3) if len(defined) else None,
        "negative_count": int((defined < 0).sum()),
        "low_or_negative_count": int((defined < 0.1).sum()),
    }
    worst = disc.dropna(subset=["Discrimination (point-biserial)"]).sort_values(
        "Discrimination (point-biserial)").head(10).reset_index(drop=True)

    def hist_table(nbins):
        counts, edges = np.histogram(defined.to_numpy(dtype=float), bins=nbins, range=(-1, 1))
        return pd.DataFrame({
            "Discrimination range": [f"{edges[i]:+.2f} to {edges[i+1]:+.2f}" for i in range(len(counts))],
            "Number of questions": counts.astype(int),
        })
    hist_exact = hist_table(24) if len(defined) else pd.DataFrame()   # matches figure 18
    hist_coarse = hist_table(8) if len(defined) else pd.DataFrame()   # for the report
    return {"summary": summary, "worst": worst, "all": disc,
            "hist_exact": hist_exact, "hist_coarse": hist_coarse}


def disagreement_overview_table(o: dict) -> pd.DataFrame:
    """The inter-judge agreement overview dict as a small table."""
    if not o or not o.get("total"):
        return pd.DataFrame()
    full_pct = round_half_up(100 * o["full_agreement"] / o["total"], 1) if o["total"] else 0.0
    return pd.DataFrame([
        {"Metric": "Responses graded by all judges", "Count": o["total"],            "Percent": "100.0%"},
        {"Metric": "Full agreement",                 "Count": o["full_agreement"],   "Percent": f"{full_pct}%"},
        {"Metric": "Judges split (disagreement)",    "Count": o["disagreements"],    "Percent": f"{o['disagreement_pct']}%"},
    ])


def write_sheet(writer, sheet_name: str, blocks) -> bool:
    """Write one or more (title, df, index) blocks STACKED into a single sheet.
    Returns True if anything was written. Lets several related tables share a sheet
    so the workbook stays small."""
    name = sheet_name[:31]
    row = 0
    wrote = False
    for title, d, idx in blocks:
        if d is None or getattr(d, "empty", True):
            continue
        d.to_excel(writer, sheet_name=name, startrow=row + 1, index=idx)
        writer.sheets[name].write(row, 0, title)
        row += len(d) + 4   # title (1) + header (1) + data + 2-row gap
        wrote = True
    return wrote


# -- Report builder -------------------------------------------------------------

def build_report(scoreboard, category_summary, judge_profile,
                 disagreement_overview,
                 base_filename, grading_mode,
                 saturation=None, cat_concord=None,
                 partial_summary=None,
                 disagreement_breakdown=None,
                 summary=None, sat_bands=None,
                 judge_pair_agree=None,
                 corr_matrix=None,
                 irr=None, splits=None, ci_tbl=None,
                 sig=None, disc=None, disc_summary=None,
                 figures=None) -> str:
    L = []
    def add(*xs): L.extend(xs)

    # Primary figures are embedded inside the section they illustrate (tagged via finish(section=...))
    # rather than dumped in a trailing gallery; each section's figures are flushed when the next
    # section starts, and the last section's on the way out.
    pending = {}
    for name, caption, ext, fsec in (figures or []):
        if ext or not fsec:
            continue
        pending.setdefault(fsec, []).append((name, caption))
    state = {"sec": None}

    def flush_figs():
        for name, caption in pending.pop(state["sec"], []):
            add("", f"![{name}](figures/{name})", "")
            if caption:
                add(f"_{caption}_", "")

    def sec(title):
        flush_figs()
        state["sec"] = title
        add("", "---", "", f"## {title}", "")
    def why(key): add("> " + "\n> ".join(EXPLAIN[key]), "")   # plain-language explainer block

    _grade_col = re.compile(r"^(Number|Percent)\s+(Correct|Partial|Incorrect)$", re.I)

    def lean(df):
        """MD-only view of a table: drop the per-grade counts/percentages (Net Score already
        summarizes them); the full breakdown stays in the workbook."""
        if df is None or getattr(df, "empty", True):
            return df
        return df[[c for c in df.columns if not _grade_col.match(str(c).strip())]]

    add("# TRAP-QA Analysis Report", "",
        f"> Generated: {now_iso()}",
        f"> Source file: `{base_filename}`",
        f"> Final decision: **{grading_mode}**",
        "> Scoring — **Net Score**, averaged across all questions and presented as a percentage.")

    # 1. Summary
    if summary is not None and not summary.empty:
        sec("Summary"); add(md_table(summary))

    # 2. Model Scoreboard
    sec("Model Scoreboard"); add(md_table(lean(scoreboard), index=True))
    add("", "_Method: ranked by **Net Score** (rationale in the header)._")

    # 3. Question Difficulty
    sec("Question Difficulty")
    add("_Method: difficulty = mean **Net Score (%)** over models; higher = more models catch the trap._", "")
    if saturation:
        s = saturation
        add(f"- Questions: **{s['total']}**",
            f"- Ceiling (every model correct): **{s['ceiling']}** ({round_half_up(100*s['ceiling']/s['total'], 1):.1f}%)",
            f"- Floor (every model wrong): **{s['floor']}** ({round_half_up(100*s['floor']/s['total'], 1):.1f}%)",
            f"- Discriminating (mixed): **{s['discriminating']}** ({round_half_up(100*s['discriminating']/s['total'], 1):.1f}%)")
    if sat_bands is not None and not sat_bands.empty:
        add("", "**How many models solve each question**", "", md_table(sat_bands))
    if saturation:
        floor_ids = saturation.get("floor_ids", [])
        add("", f"**Zero-correct questions — {len(floor_ids)}**", "",
            (", ".join(map(str, floor_ids)) if floor_ids else "_none_"))

    # 4. Categories
    sec("Categories")
    if cat_concord is not None:
        add(f"- Cross-model agreement on category difficulty (mean pairwise Spearman): **{cat_concord}**")
        add("_Method: **Spearman rank** correlation (not Pearson) — we care whether models agree on "
            "the ORDER of category difficulty, not the absolute Net Score, and rank correlation is robust "
            "to models sitting at different overall levels. 1 = perfect agreement on hardest-to-easiest._")
    if category_summary is not None and not category_summary.empty:
        add("", "**Per-category difficulty**", "", md_table(lean(category_summary)))

    # 6. Disagreement -- xlsx-only now (the Disagreement sheet); dropped from the report.

    # 7. (Decider-vs-consensus analysis removed.)

    # 8. Model Relationships (score-correlation heatmap + matrix live in the workbook only).

    # 9. Partial Usage
    if partial_summary:
        sec("Partial Usage")
        p = partial_summary
        npar, ninc = p.get("n_partial", 0), p.get("n_incorrect", 0)
        if npar + ninc:
            add(f"- Partial grades out of all failures (partial / (partial + incorrect)): "
                f"**{npar}** / {npar + ninc} ({round_half_up(100 * npar / (npar + ninc), 1):.1f}%)"
                "  _— how often a failing answer is a near-miss rather than fully fooled; "
                "the per-model / per-category split is in the Partial_Usage sheet._")
        if "partial_defined_questions" in p:
            add(f"- Questions with a partial rubric defined: **{p['partial_defined_questions']}** / "
                f"{p['n_questions']} ({p['partial_defined_pct']})")
            add(f"- Of those, a partial grade was used in the graded responses: "
                f"**{p['defined_with_partial_used']}** / {p['partial_defined_questions']} "
                f"({p['defined_with_partial_used_pct']})")
            binary = p.get("partial_on_binary_questions", [])
            add(f"- ⚠️ partial assigned on **{len(binary)}** question(s) with NO partial rubric: "
                f"{', '.join(map(str, binary))}" if binary
                else "- No partials on questions lacking a partial rubric (consistent with the rubrics)")
        else:
            add("- _Partial-rubric coverage needs the dataset (TRAP-QA.xlsx); not available for this run._")

    # 10. Judge Validity is entirely SECONDARY -- inter-rater reliability (A.ii) and decider-on-split
    #     (A.iii) live in the workbook (Judge_Validity sheet) + extended figures only.

    # 11. Leaderboard rigor (B.i confidence intervals + B.ii pairwise significance) is in the workbook
    #     (XLSX) only -- kept out of the report body.

    # 12. Item discrimination (C.i). The per-question worst list stays in the workbook (XLSX) only.
    if disc and disc.get("summary"):
        sec("Item Discrimination")
        why("discrimination")
        s = disc.get("summary", {})
        add(f"- Questions scored (had pass/fail variation): **{s.get('questions_scored')}**",
            f"- Mean discrimination: **{s.get('mean')}**",
            f"- Negative — higher-performing models overthink these: **{s.get('negative_count')}**  ·  low or negative discrimination (<0.1): **{s.get('low_or_negative_count')}**")

    flush_figs()
    if pending:   # a figure tagged with a section that never rendered -- surface it, don't drop it
        print(f"  NOTE: primary figure(s) with no matching report section: "
              f"{{{', '.join(f'{k}: {[n for n, _ in v]}' for k, v in pending.items())}}}")
    add("", "---", "")
    return "\n".join(L)


# -- Figures --------------------------------------------------------------------

GRADE_COLORS = {"correct": "#2e9e5b", "partial": "#e0a106", "incorrect": "#d1495b"}


def render_figures(run_dir: str, df: pd.DataFrame, models: list, jcols: list, C: dict, run_label: str = "") -> list:
    """Draw every applicable figure into <run_dir>/figures/. Each figure is stamped with
    `run_label` (which grading configuration it is) so it is self-contained, and carries an
    italic caption explaining what it measures / how to read it. Returns a list of
    (filename, caption) for the report's Figures section. Every plot is guarded so a
    missing input just skips that figure."""
    outdir = os.path.join(run_dir, "figures")
    extdir = os.path.join(outdir, "extended")   # secondary results (kept out of the report body)
    os.makedirs(extdir, exist_ok=True)
    # Clear previously-rendered PNGs so renamed/removed figures don't linger as stale files.
    for d in (outdir, extdir):
        for f in os.listdir(d):
            if f.lower().endswith(".png"):
                try:
                    os.remove(os.path.join(d, f))
                except OSError:
                    pass
    sns.set_theme(style="whitegrid", font_scale=0.9)
    index = []

    def finish(fig, name, caption, extended=False, section=None):
        # A caption is only worth carrying when it adds background the figure cannot show
        # on its own; pass "" for figures that would merely restate the metric. The config stamp
        # (run_label) lives at the BOTTOM: a new line under the caption if there is one, else on
        # its own as the caption.
        caption = (caption or "").strip()
        wrapped = textwrap.fill(caption, 118) if caption else ""
        lines = (wrapped.count("\n") + 1) if wrapped else 0
        if run_label:
            lines += 1                              # the config stamp gets its own bottom line
        cap = min(0.42, 0.09 + 0.05 * lines) if lines else 0.0   # bottom band reserved for both
        # tight_layout with rect fits the axes AND their (possibly long/rotated) tick labels
        # above the reserved band, so nothing overlaps the caption/stamp.
        try:
            fig.tight_layout(rect=[0.0, cap, 1.0, 0.98])
        except Exception:
            if cap:
                fig.subplots_adjust(bottom=cap + 0.08)
        # center the caption on the plotting area (grid), not the whole figure
        boxes = [a.get_position() for a in fig.axes]
        cx = (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2 if boxes else 0.5
        if wrapped and run_label:   # config appended as the caption's last line
            fig.text(cx, cap / 2, wrapped + "\n" + run_label, ha="center", va="center",
                     fontsize=8, style="italic", color="#333")
        elif wrapped:
            fig.text(cx, cap / 2, wrapped, ha="center", va="center", fontsize=8, style="italic", color="#333")
        elif run_label:
            fig.text(cx, cap / 2, run_label, ha="center", va="center", fontsize=7.5, color="#888")
        relname = os.path.join("extended", name) if extended else name
        fig.savefig(os.path.join(extdir if extended else outdir, name), dpi=120)
        plt.close(fig)
        index.append((relname, caption, extended, section))

    def slug_series(s):
        return [slugify(x) for x in s]

    # 1. Scoreboard - Net Score per model
    sb = C.get("scoreboard")
    netcol = next((c for c in sb.columns if c.startswith("Net Score")), None) if sb is not None else None
    if sb is not None and netcol:
        d = sb.sort_values(netcol)
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ["#2e9e5b" if v >= 0 else "#d1495b" for v in d[netcol]]
        bars = ax.barh(slug_series(d["Model"]), d[netcol], color=colors)
        ax.bar_label(bars, fmt=hufmt(1), fontsize=7, padding=2)
        ax.axvline(0, color="#888", lw=0.8)
        xlo = -100 if d[netcol].min() < 0 else 0   # signed axis only when something is negative
        ax.set_xlim(xlo, 100)
        xticks = list(range(xlo, 101, 50 if xlo < 0 else 20))
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{t}\n(best possible)" if t == 100 else f"{t}\n(worst possible)" if t == -100 else str(t) for t in xticks])
        ax.set_xlabel("Net Score (%)"); ax.set_title("Model leaderboard")
        # No caption: the axis label and the Net Score definition (README) already say everything.
        finish(fig, "01_scoreboard_net_score.png", "", section="Model Scoreboard")

    # 2. Net Score with bootstrap 95% confidence intervals (B.i)
    ci = C.get("ci_tbl")
    if ci is not None and not ci.empty:
        d = ci.sort_values("Net Score (%)")
        fig, ax = plt.subplots(figsize=(8, 5))
        y = np.arange(len(d))
        err = [d["Net Score (%)"] - d["95% CI Low"], d["95% CI High"] - d["Net Score (%)"]]
        bars = ax.barh(y, d["Net Score (%)"], xerr=err, color="#4c78a8", capsize=3, error_kw={"ecolor": "#333", "lw": 1})
        ax.bar_label(bars, fmt=hufmt(1), label_type="center", color="white", fontsize=7)
        ax.axvline(0, color="#888", lw=0.8)
        ax.set_yticks(y); ax.set_yticklabels(d["Model"])
        ax.set_xlabel("Net Score (%)"); ax.set_title("Leaderboard with 95% confidence intervals")
        finish(fig, "02_netscore_confidence_intervals.png",
               "Net Score per model with bootstrap 95% confidence intervals (the band the true score "
               "plausibly sits in given only ~n questions). If two models' bars OVERLAP, the gap between them "
               "is within noise and their ranking is not reliable.", extended=True)

    # 3. Grade mix per model (100% stacked)
    g = df[df["Final_Grade"].isin(VALID_GRADES)]
    if not g.empty:
        mix = (g.groupby("Model")["Final_Grade"].value_counts(normalize=True).unstack(fill_value=0)
               .reindex(columns=list(VALID_GRADES), fill_value=0))
        mix = mix.loc[mix["correct"].sort_values().index]
        fig, ax = plt.subplots(figsize=(8, 5))
        left = np.zeros(len(mix))
        for grd in VALID_GRADES:
            seg = mix[grd].to_numpy() * 100
            c = ax.barh(slug_series(mix.index), seg, left=left, color=GRADE_COLORS[grd], label=grd)
            ax.bar_label(c, labels=[f"{round_half_up(v, 0):.0f}" if v >= 6 else "" for v in seg],
                         label_type="center", color="white", fontsize=7)
            left += seg
        ax.set_xlabel("Percent of responses"); ax.set_title("Grade mix per model (final grade)")
        ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False)
        finish(fig, "03_grade_mix_by_model.png",
               "Share of each model's final grades that are correct / partial / incorrect. A wider green band "
               "= more fully-correct answers; a wide red band = more incorrect answers.", extended=True)

    # 4. Overall grade distribution (pie)
    if not g.empty:
        counts = g["Final_Grade"].value_counts().reindex(list(VALID_GRADES), fill_value=0)
        fig, ax = plt.subplots(figsize=(6, 5.5))
        ax.pie(counts.values, labels=[f"{k}\n{v}" for k, v in counts.items()],
               colors=[GRADE_COLORS[k] for k in counts.index], autopct="%1.1f%%", startangle=90,
               wedgeprops={"edgecolor": "white"})
        ax.set_title("Overall grade distribution (all models)")
        finish(fig, "04_overall_grades_pie.png",
               "Every (question, model) final grade pooled across all models. The overall balance of "
               "correct vs partial vs incorrect on the benchmark.", extended=True)

    # 5, 7. Heatmaps: category Net Score, score correlation
    cm = C.get("category_matrix")
    if cm is not None and not cm.empty:
        cats_full = [str(c) for c in cm.columns]
        idx_labels = [str(i + 1) for i in range(len(cats_full))]   # short axis labels; legend in caption
        fig, ax = plt.subplots(figsize=(min(11, 3 + 0.9 * cm.shape[1]), 5.5))
        sns.heatmap(hu_round(cm, 0), annot=True, fmt=".0f", cmap="RdYlGn", center=0, vmin=-100, vmax=100,
                    cbar_kws={"label": "Net Score (%)"}, ax=ax, linewidths=.5, xticklabels=idx_labels)
        ax.set_xlabel("Category (numbered - see legend below)")
        plt.setp(ax.get_xticklabels(), rotation=0)
        ax.set_title("Net Score by model x category (%)")
        legend = "    ".join(f"{i + 1} = {c}" for i, c in enumerate(cats_full))
        finish(fig, "05_category_netscore_heatmap.png",
               "Each model's Net Score within each category of "
               "common-sense catch. Red = fooled (negative), green = high score; a column red for everyone is a "
               "hard category.    Categories:    " + legend, extended=True)
    corr = C.get("corr_matrix")
    if corr is not None and not corr.empty:
        fig, ax = plt.subplots(figsize=(8.5, 7))
        sns.heatmap(hu_round(corr.astype(float), 2), annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1,
                    ax=ax, linewidths=.5, cbar_kws={"label": "Pearson r"})
        ax.set_title("Per-question Net Score correlation")
        finish(fig, "07_score_correlation_heatmap.png",
               "Pearson correlation of the per-question Net Score (+1/0/-1) between each model pair. High = the "
               "two models tend to win and lose on the same questions (similar success/failure patterns).",
               extended=True)

    # 8. Fully-correct bands per question, as a pie (C.ii)
    bands = C.get("sat_bands")
    if bands is not None and not bands.empty:
        d = bands[bands["Number of Questions"] > 0]
        # All-warm ramp by band order: crimson -> orange-red -> orange -> amber -> yellow-gold ->
        # gold-green (only the last band tips slightly green).
        palette = ["#d1495b", "#e2694a", "#ec8a3f", "#f2a52e", "#eecb3e", "#c2bd49"]
        colors = [palette[i] if i < len(palette) else "#4c78a8" for i in d.index]
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        ax.pie(d["Number of Questions"].to_numpy(),
               labels=[f"{lbl}\n{n}" for lbl, n in zip(d["Models correct (band)"], d["Number of Questions"])],
               colors=colors, autopct="%1.1f%%", startangle=90, wedgeprops={"edgecolor": "white"})
        ax.set_title("How many models solve each question")
        finish(fig, "08_models_correct_bands_pie.png",
               "Each question binned by how many of the models answered it fully correctly: None = a blind spot no "
               "model solved, All = every model got it, and the bands in between are where the models split.", section="Question Difficulty")

    # 9. Inter-rater reliability (A.ii)
    irr = C.get("irr")
    if irr is not None and not irr.empty:
        d = irr.dropna(subset=["Value"])
        fig, ax = plt.subplots(figsize=(8.5, 5))
        bars = ax.barh(d["Coefficient"], d["Value"], color="#6a4c93")
        ax.bar_label(bars, fmt=hufmt(2), fontsize=7, padding=2)
        for lo, hi, lab in [(0, .2, "slight"), (.2, .4, "fair"), (.4, .6, "moderate"),
                            (.6, .8, "substantial"), (.8, 1.0, "almost perfect")]:
            ax.axvspan(lo, hi, color="#000", alpha=0.03)
        ax.set_xlim(0, 1); ax.set_xlabel("Agreement coefficient (0-1)")
        ax.set_title("Chance-corrected judge agreement")
        finish(fig, "09_inter_rater_reliability.png",
               "How much the judges agree after removing agreement expected by chance. Scale: <.2 slight, .2-.4 "
               "fair, .4-.6 moderate, .6-.8 substantial, .8-1 almost perfect. Higher = the rubric is applied "
               "consistently across judges.", extended=True)

    # 10. Judge grade mix (leniency)
    if len(jcols) >= 1:
        rows = {}
        for c in jcols:
            mc = c.replace("_Grade", "_Model")
            jn = slugify(df[mc].dropna().iloc[0]) if mc in df.columns and df[mc].notna().any() else c
            vc = df[c].map(norm_grade)
            vc = vc[vc != ""]
            if len(vc):
                rows[jn] = vc.value_counts(normalize=True).reindex(list(VALID_GRADES), fill_value=0)
        if rows:
            jm = pd.DataFrame(rows).T
            fig, ax = plt.subplots(figsize=(8, 4.5))
            left = np.zeros(len(jm))
            for grd in VALID_GRADES:
                seg = jm[grd].to_numpy() * 100
                c = ax.barh(jm.index, seg, left=left, color=GRADE_COLORS[grd], label=grd)
                ax.bar_label(c, labels=[f"{round_half_up(v, 0):.0f}" if v >= 6 else "" for v in seg],
                             label_type="center", color="white", fontsize=7)
                left += seg
            ax.set_xlabel("Percent of grades given"); ax.set_title("Judge leniency - grade mix")
            ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False)
            finish(fig, "10_judge_grade_mix.png",
                   "The mix of grades each JUDGE hands out across all responses. A judge with a larger green "
                   "share is more lenient; a larger red share is harsher. Big differences hint at judge bias.",
                   extended=True)

    # 12-13. Decider on split decisions (A.iii)
    sp = C.get("splits") or {}
    if sp:
        al = sp["alignment"]
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        bars = ax.bar(al["Judge"], al["Percent"], color="#6a4c93")
        ax.bar_label(bars, fmt=hufmt(1), fontsize=7, padding=2)
        baseline = 100 / max(1, len(al))
        ax.axhline(baseline, ls="--", color="#888", lw=0.8,
                   label=f"equal-alignment baseline ({round_half_up(baseline, 0):.0f}%)")
        ax.set_ylabel("% of split rows decider agrees"); ax.set_ylim(0, 100)
        ax.set_title(f"Whom the decider sides with on {sp['splits']} split rows")
        ax.legend(frameon=False, fontsize=7)
        finish(fig, "12_decider_split_alignment.png",
               "On responses where the judges did NOT all agree, the share of those rows where each judge's "
               "grade matched the final Decider's. The dashed line is the equal-alignment baseline (100 / number "
               "of judges): a bar above it = the decider sides with that judge more than chance, below it = less.", extended=True)
        ln = sp["lean"]
        fig, ax = plt.subplots(figsize=(6, 5.5))
        # Neutral palette on purpose: stricter vs more-lenient has no good/bad valence, so do NOT
        # reuse the correct=green / incorrect=red grade colors (a 50/50 green-red pie would misread
        # as 'half the verdicts are wrong').
        ax.pie(ln["Count"], labels=[f"{r['On split rows the decider is']}\n{r['Count']}" for _, r in ln.iterrows()],
               autopct="%1.0f%%", colors=["#4c78a8", "#e0a106", "#b0b0b0"], startangle=90,
               wedgeprops={"edgecolor": "white"})
        ax.set_title("Decider lean on split rows")
        finish(fig, "13_decider_split_lean.png",
               "On split rows, whether the decider's grade landed below (stricter), above (more lenient), or at "
               "the judges' mean Net Score. A balanced split = the decider is not systematically harsh or soft.", extended=True)

    # 15-16. McNemar (B.ii)
    sig = C.get("sig") or {}
    adj = sig.get("adjacent")
    if adj is not None and not adj.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        colors = ["#2e9e5b" if p < 0.05 else "#bbbbbb" for p in adj["p-value"]]
        bars = ax.bar(adj["Rank"], adj["p-value"], color=colors)
        ax.bar_label(bars, fmt=hufmt(3), fontsize=7, padding=2)
        ax.axhline(0.05, ls="--", color="#d1495b", lw=1, label="p = 0.05")
        ax.set_ylabel("McNemar p-value"); ax.set_title("Are adjacent leaderboard ranks distinguishable?")
        ax.set_xlabel("Adjacent rank pair (higher vs lower)"); ax.legend(frameon=False)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        finish(fig, "15_mcnemar_adjacent_pvalues.png",
               "For each pair of neighbouring leaderboard ranks, McNemar's test on the questions where they "
               "disagree. Bars below the red line (p<0.05, green) are real differences; bars above it mean the "
               "two ranks are within noise and cannot be separated.", extended=True)
    pmat = sig.get("matrix")
    if pmat is not None and not pmat.empty:
        fig, ax = plt.subplots(figsize=(8.5, 7))
        sns.heatmap(hu_round(pmat.astype(float), 2), annot=True, fmt=".2f", cmap="RdYlGn", vmin=0, vmax=0.2,
                    ax=ax, linewidths=.5, cbar_kws={"label": "p-value (capped at .2)"})
        ax.set_title("Pairwise significance - McNemar p-values")
        finish(fig, "16_mcnemar_pvalue_matrix.png",
               "McNemar p-value for every pair of models (ordered by rank). Green (small p) = the two models "
               "are statistically distinguishable; red (large p) = their difference is not significant.",
               extended=True)

    # 18-19. Item discrimination (C.i)
    disc = (C.get("disc") or {}).get("all")
    if disc is not None and not disc.empty:
        dd = disc.dropna(subset=["Discrimination (point-biserial)"])
        if not dd.empty:
            fig, ax = plt.subplots(figsize=(9, 5))
            n, _, patches = ax.hist(dd["Discrimination (point-biserial)"], bins=24, color="#4c78a8", edgecolor="white")
            ax.bar_label(patches, labels=[str(int(v)) if v > 0 else "" for v in n], fontsize=6, padding=1)
            ax.axvline(0, color="#d1495b", ls="--", lw=1, label="0 (uninformative)")
            ax.set_xlabel("Point-biserial discrimination"); ax.set_ylabel("Number of questions")
            ax.set_title("Item discrimination distribution"); ax.legend(frameon=False)
            finish(fig, "18_item_discrimination_hist.png",
                   "Per question, the correlation between which models get it right and their overall ability. "
                   "Right of 0 = separates by ability (higher-performing models catch the trap, lower-performing ones fall for it); at "
                   "0 = uninformative; LEFT of 0 = lower-performing models pass while higher-performing ones fail — the higher-performing "
                   "models overthink these.",
                   extended=True)
            fig, ax = plt.subplots(figsize=(8, 5))
            sc = ax.scatter(dd["Models correct"], dd["Discrimination (point-biserial)"],
                            c=dd["Discrimination (point-biserial)"], cmap="RdYlGn", vmin=-0.6, vmax=0.6,
                            edgecolor="#555", linewidth=0.3)
            ax.axhline(0, color="#888", lw=0.8)
            ax.set_xlabel("Number of models correct (difficulty)"); ax.set_ylabel("Discrimination")
            ax.set_title("Discrimination vs difficulty"); fig.colorbar(sc, label="discrimination")
            finish(fig, "19_discrimination_vs_difficulty.png",
                   "Each dot is a question: x = how many models got it right (difficulty), y = its discrimination. "
                   "Red dots low on the chart are questions the higher-performing models overthink — the lower-performing models are "
                   "the ones passing. Questions everyone passes or everyone fails are undefined and omitted.",
                   extended=True)

    # 20. Per-category difficulty bar (mean Net Score over every graded response in the category)
    cs = C.get("category_summary")
    if cs is not None and not cs.empty and "Net Score (%)" in cs.columns:
        d = cs.sort_values("Net Score (%)")
        fig, ax = plt.subplots(figsize=(9, 5.5))
        colors = ["#2e9e5b" if v >= 0 else "#d1495b" for v in d["Net Score (%)"]]
        bars = ax.barh(d["Category"].astype(str), d["Net Score (%)"], color=colors)
        ax.bar_label(bars, fmt=hufmt(1), fontsize=7, padding=2)
        ax.axvline(0, color="#888", lw=0.8)
        xlo = -100 if d["Net Score (%)"].min() < 0 else 0   # signed axis only when something is negative
        ax.set_xlim(xlo, 100)
        xticks = list(range(xlo, 101, 50 if xlo < 0 else 20))
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{t}\n(best possible)" if t == 100 else f"{t}\n(worst possible)" if t == -100 else str(t) for t in xticks])
        ax.set_xlabel("Net Score (%)"); ax.set_ylabel("")
        ax.set_title("Per-category difficulty")
        finish(fig, "20_category_difficulty_bar.png",
               "Each category's mean Net Score over all of its graded responses (one response = one model "
               "on one question). Lower bars = harder categories where models are fooled more often; "
               "higher = categories models handle well.", section="Categories")

    return index


# -- Main -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="TRAP-QA Metrics Aggregator")
    parser.add_argument("--file", type=str, default=None,
                        help="Graded CSV filename (from data/evaluated/)")
    args = parser.parse_args()

    graded_path = select_graded_file(args.file)
    base_filename = safe_filename(
        os.path.splitext(os.path.basename(graded_path))[0].removeprefix("graded_")
    )
    print(f"\nAnalyzing: {os.path.basename(graded_path)}")

    df = pd.read_csv(graded_path)
    df, jcols, decider_used = attach_scores(df)
    models = sorted(df["Model"].unique().tolist())
    n_questions = df["ID"].nunique()
    # A single-grader run (one judge, no decider) has no judge-vs-judge or judge-vs-decider
    # analyses -- those are skipped; only model-level ones apply.
    single_judge = len(jcols) == 1 and not decider_used
    if decider_used:
        # Name the run's OWN decider (from the CSV), not the global config default.
        dm = (df["Decider_Model"].dropna().iloc[0]
              if "Decider_Model" in df.columns and df["Decider_Model"].notna().any() else DECIDER_MODEL)
        grading_mode = f"Decider ({slugify(dm)})"
    elif single_judge:
        jm_col = jcols[0].replace("_Grade", "_Model")
        jname = slugify(df[jm_col].dropna().iloc[0]) if jm_col in df.columns and df[jm_col].notna().any() else jcols[0]
        grading_mode = f"Single grader ({jname})"
    else:
        grading_mode = "Judge panel (no decider)"
    print(f"   {n_questions} questions x {len(models)} models | decision: {grading_mode}")
    print(f"   metric: Net Score (%)\n")

    # Short self-contained config label stamped on every figure.
    if decider_used:
        panel = next((t for t in ("high-cost", "low-cost") if base_filename.startswith(t)), "")
        fusion_desc = f"{panel} jury fusion" if panel else "jury fusion"
        run_label = f"{fusion_desc}, {slugify(dm)} decider"
    elif single_judge:
        run_label = f"{jname} grading solo"
    else:
        run_label = "judge panel (no decider)"

    run_dir = os.path.dirname(graded_path)
    prefix = os.path.join(run_dir, f"analysis_{base_filename}")

    # -- Compute every table ----------------------------------------------------
    scoreboard       = compute_scoreboard(df, models, n_questions)
    distributions    = compute_distributions(df, models)
    disagree_overview, disagree_breakdown = compute_disagreement(df, jcols)
    disagree_hist    = compute_disagreement_distribution(df, jcols)
    judge_pair_agree = compute_judge_pair_agreement(df, jcols)
    judge_profile    = pd.DataFrame() if single_judge else compute_judge_profile(df, jcols, decider_used)
    corr_matrix      = compute_model_correlation(df, models)
    category_summary = compute_category_summary(df)
    sat_hist, sat_summary = compute_saturation(df, models)          # C.ii
    sat_bands        = saturation_bands(sat_hist, len(models))      # C.ii (5-band view)
    category_matrix  = compute_category_matrix(df)                  # D.ii
    cat_concord      = category_concordance(category_matrix)        # D.ii
    partial_usage, partial_summary = compute_partial_usage(df, models, DATASET_FILE)  # E.ii
    # Advanced statistics (roadmap A / B / C)
    irr              = compute_irr(df, jcols)                       # A.ii
    splits           = compute_decider_on_splits(df, jcols)        # A.iii
    ci_tbl           = compute_leaderboard_ci(df, models)          # B.i
    sig              = compute_pairwise_significance(df, models)    # B.ii
    disc             = compute_item_discrimination(df, models)     # C.i
    disc_summary_df = pd.DataFrame([{
        "Questions scored (had variation)": disc["summary"]["questions_scored"],
        "Mean discrimination": disc["summary"]["mean"],
        "Negative (higher-performing models overthink)": disc["summary"]["negative_count"],
        "Low or negative discrimination (< 0.1)": disc["summary"]["low_or_negative_count"],
    }]) if disc.get("summary") else pd.DataFrame()

    # -- Headline summary + difficulty distribution -----------------------------
    summary_df = compute_summary(scoreboard, category_summary, disagree_overview,
                                 partial_summary, n_questions, len(models))
    overview_df = disagreement_overview_table(disagree_overview)

    # -- Consolidated workbook: related tables stacked within a sheet -----------
    workbook = [
        ("Summary",             [("Run summary", summary_df, False)]),
        ("Model_Scoreboard",    [("Per-model performance", scoreboard, True),
                                 ("Grade distribution", distributions, False)]),
        ("Question_Difficulty", [("Models that solve each question", sat_hist, False)]),
        ("Categories",          [("Model x category Net Score (%)", category_matrix, True),
                                 ("Per-category difficulty", category_summary, False)]),
        ("Judge_Profile",       [("Per-judge profile", judge_profile, False)]),
        ("Disagreement",        [("Overall", overview_df, False),
                                 ("Judge-pair agreement", judge_pair_agree, False),
                                 ("By model and category", disagree_breakdown, False),
                                 ("Disagreements per question", disagree_hist, False)]),
        ("Model_Relationships", [("Score correlation", corr_matrix, True)]),
        ("Partial_Usage",       [("Partial-grade usage", partial_usage, False)]),
    ]

    # -- New: judge-validity, leaderboard-rigor, and item-discrimination sheets --
    validity_blocks = []
    if irr is not None and not irr.empty:
        validity_blocks += [("What this measures - inter-rater reliability (A.ii)", explain("irr"), False),
                            ("Chance-corrected judge agreement", irr, False)]
    if splits:
        validity_blocks += [("What this measures - decider on split decisions (A.iii)", explain("splits"), False),
                            (f"Whom the decider sides with (on {splits['splits']} split rows)", splits["alignment"], False),
                            ("Decider lean on split rows", splits["lean"], False)]

    rigor_blocks = []
    if ci_tbl is not None and not ci_tbl.empty:
        rigor_blocks += [("What this measures - confidence intervals (B.i)", explain("ci"), False),
                         ("Net Score with bootstrap 95% CI", ci_tbl, False)]
    if sig.get("adjacent") is not None and not sig["adjacent"].empty:
        rigor_blocks += [("What this measures - pairwise significance (B.ii)", explain("mcnemar"), False),
                         ("Adjacent-rank McNemar tests", sig["adjacent"], False),
                         ("Full pairwise p-value matrix", sig["matrix"], True)]

    disc_blocks = []
    if disc.get("summary"):
        disc_blocks += [("What this measures - item discrimination (C.i)", explain("discrimination"), False),
                        ("Overall", disc_summary_df, False)]
        if disc.get("hist_exact") is not None and not disc["hist_exact"].empty:
            disc_blocks.append(("Discrimination distribution (24 bins)", disc["hist_exact"], False))
        if disc.get("worst") is not None and not disc["worst"].empty:
            disc_blocks.append(("Least / negatively discriminating questions (higher-performing models overthink these)", disc["worst"], False))

    workbook += [
        ("Judge_Validity",      validity_blocks),
        ("Leaderboard_Rigor",   rigor_blocks),
        ("Item_Discrimination", disc_blocks),
    ]
    xlsx_path = f"{prefix}.xlsx"
    written = []
    with pd.ExcelWriter(xlsx_path, engine="xlsxwriter") as writer:
        for name, blocks in workbook:
            if write_sheet(writer, name, blocks):
                written.append(name)
    print(f"  Saved: {os.path.basename(xlsx_path)}  ->  {len(written)} sheets: {', '.join(written)}")
    if category_matrix is None or category_matrix.empty:
        print("  NOTE: no Category data in this run - category tables omitted")

    # -- Figures: draw everything into <run_dir>/figures/ ----------------------
    # Rendered before the narrative so each primary figure can be embedded in its own section.
    fig_index = render_figures(run_dir, df, models, jcols, {
        "scoreboard": scoreboard, "ci_tbl": ci_tbl, "category_matrix": category_matrix,
        "category_summary": category_summary,
        "corr_matrix": corr_matrix, "sat_hist": sat_hist, "sat_bands": sat_bands,
        "irr": irr, "splits": splits, "sig": sig,
        "disc": disc,
    }, run_label=run_label)

    # -- Human-readable narrative (mirrors the workbook sheets) ----------------
    report = build_report(scoreboard, category_summary, judge_profile,
                          disagree_overview, base_filename, grading_mode,
                          saturation=sat_summary, cat_concord=cat_concord,
                          partial_summary=partial_summary,
                          disagreement_breakdown=disagree_breakdown,
                          summary=summary_df, sat_bands=sat_bands,
                          judge_pair_agree=judge_pair_agree,
                          corr_matrix=corr_matrix,
                          irr=irr, splits=splits, ci_tbl=ci_tbl,
                          sig=sig, disc=disc, disc_summary=disc_summary_df,
                          figures=fig_index)
    if fig_index:
        n_ext = sum(1 for *_, ext, _s in fig_index if ext)
        print(f"  Saved: {len(fig_index)} figures ({n_ext} in extended/) -> "
              f"{os.path.join(os.path.basename(run_dir), 'figures')}/")

    with open(f"{prefix}_report.md", "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  Saved: analysis_{base_filename}_report.md")
    print("\nDone.")


if __name__ == "__main__":
    main()
