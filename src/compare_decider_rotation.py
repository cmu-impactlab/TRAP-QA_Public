"""Compare all four fusion deciders within the high-cost and low-cost jury tiers.

Run after all six pending rotations complete:
    python src/compare_decider_rotation.py
"""

import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import EVALUATED_DIR, FUSION_RUNS, NET_SCORE_MAP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "data", "comparisons")
VALID = {"correct", "partial", "incorrect"}


def csv_path(run):
    return os.path.join(EVALUATED_DIR, run, f"graded_{run}.csv")


def cohen_kappa(a, b):
    labels = sorted(VALID)
    n = len(a)
    if not n:
        return np.nan
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = sum((a.count(label) / n) * (b.count(label) / n) for label in labels)
    return np.nan if expected == 1 else (observed - expected) / (1 - expected)


def load_tier(tier):
    runs = [run for run, spec in FUSION_RUNS.items() if spec["tier"] == tier]
    frames = []
    for run in runs:
        path = csv_path(run)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {path}; finish the rotation first.")
        df = pd.read_csv(path, keep_default_na=False)
        if "Decider_Grade" not in df or not df["Decider_Grade"].astype(str).str.lower().isin(VALID).all():
            raise ValueError(f"{run} is incomplete; finish or resume its decider batch first.")
        df = df[["ID", "Model", "Category", "Decider_Grade"]].copy()
        df["Run"] = run
        df["Grade"] = df.pop("Decider_Grade").str.lower()
        frames.append(df)
    long = pd.concat(frames, ignore_index=True)
    expected = len(long[long.Run == runs[0]])
    if any(len(long[long.Run == run]) != expected for run in runs):
        raise ValueError(f"{tier} runs have unequal cell coverage")
    return runs, long


def analyze_tier(tier):
    runs, long = load_tier(tier)
    wide = long.pivot(index=["ID", "Model", "Category"], columns="Run", values="Grade").reset_index()
    pair_rows = []
    for left, right in combinations(runs, 2):
        a, b = wide[left].tolist(), wide[right].tolist()
        pair_rows.append({"Decider A": left, "Decider B": right, "Cells": len(a),
                          "Exact agreement (%)": round(100 * sum(x == y for x, y in zip(a, b)) / len(a), 2),
                          "Cohen kappa": round(cohen_kappa(a, b), 4)})
    pairwise = pd.DataFrame(pair_rows)

    scored = long.assign(Net_Score=long.Grade.map(NET_SCORE_MAP))
    score = (scored.groupby(["Run", "Model"], as_index=False).Net_Score.mean()
             .assign(**{"Net Score (%)": lambda x: (100 * x.pop("Net_Score")).round(2)}))
    score["Rank"] = score.groupby("Run")["Net Score (%)"].rank(ascending=False, method="min").astype(int)
    stability = (score.pivot(index="Model", columns="Run", values="Net Score (%)").reset_index())
    run_cols = [r for r in runs]
    stability["Score range (points)"] = stability[run_cols].max(axis=1) - stability[run_cols].min(axis=1)
    rank = score.pivot(index="Model", columns="Run", values="Rank").reset_index()
    rank["Rank range"] = rank[run_cols].max(axis=1) - rank[run_cols].min(axis=1)
    stability = stability.merge(rank[["Model", "Rank range"]], on="Model").sort_values("Score range (points)", ascending=False)
    winners = score.loc[score.groupby("Run")["Rank"].idxmin(), ["Run", "Model", "Net Score (%)"]].rename(columns={"Model": "Winner"})

    wide["Distinct final grades"] = wide[runs].nunique(axis=1)
    variation = (wide.groupby("Distinct final grades", as_index=False).size().rename(columns={"size": "Cells"}))
    variation["Percent"] = (100 * variation.Cells / len(wide)).round(2)
    volatile = wide[wide["Distinct final grades"] > 1].copy()
    return {"runs": runs, "pairwise": pairwise, "scores": score, "stability": stability,
            "winners": winners, "variation": variation, "volatile": volatile}


def write_report(results):
    lines = ["# TRAP-QA decider-rotation comparison", "",
             "Each tier holds its three independent judge inputs fixed and changes only the model that fuses them.", ""]
    for tier, result in results.items():
        lines += [f"## {tier.capitalize()} tier", "", "### Winner by decider", "",
                  result["winners"].to_markdown(index=False), "", "### Verdict variation", "",
                  result["variation"].to_markdown(index=False), "", "### Pairwise decider agreement", "",
                  result["pairwise"].to_markdown(index=False), ""]
    return "\n".join(lines)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    results = {tier: analyze_tier(tier) for tier in ("high-cost", "low-cost")}
    xlsx = os.path.join(OUT_DIR, "decider_rotation.xlsx")
    with pd.ExcelWriter(xlsx, engine="xlsxwriter") as writer:
        for tier, result in results.items():
            prefix = tier.capitalize()
            for suffix, table in (("Pairwise", result["pairwise"]), ("Scores", result["scores"]),
                                  ("Stability", result["stability"]), ("Winners", result["winners"]),
                                  ("Variation", result["variation"]), ("Variable_cells", result["volatile"])):
                table.to_excel(writer, sheet_name=f"{prefix}_{suffix}"[:31], index=False)
    report_path = os.path.join(OUT_DIR, "decider_rotation_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(write_report(results))
    print(f"Saved: {xlsx}")
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
