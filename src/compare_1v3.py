"""
compare_1v3.py - TRAP-QA judge self-preference (rotation-aware)
==============================================================
One analysis over the eight rotation members (each tier = 3 judges + 1 decider;
every member serves once as the fusion decider, and its solo grades live in
data/evaluated/{tier}-single/{member}-alone/):

  Judge self-preference (7 of the 8 members are also candidate models; gpt-oss is
  not): grading ALONE, how much more lenient a member is on its OWN model's
  responses than its peers are, vs the same gap on other models.

There is no workbook. Output (data/comparisons/):
    figures/1_judge_self_preference.png
    compare_1v3_report.md

Usage:
    python src/compare_1v3.py
"""

import os
import shutil
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import NET_SCORE_MAP, EVALUATED_DIR, TOP_MODELS, FUSION_RUNS, PANELS
from analyze import (
    VALID_GRADES, now_iso, slugify, md_table, norm_grade,
    judge_grade_columns, round_half_up, hufmt,
)

TIERS = ("high-cost", "low-cost")
MODELS = set(m["model"] for m in TOP_MODELS)                     # the candidate models
SHORT = {
    spec["decider"]: run.removeprefix("high-cost-").removeprefix("low-cost-")
    for run, spec in FUSION_RUNS.items()
}
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMPARE_DIR = os.path.join(_ROOT, "data", "comparisons")
TIER_COLOR = {"high-cost": "#dc2626", "low-cost": "#15803d"}    # name color = which panel


# -- Loading -------------------------------------------------------------------

def _pearson(a, b):
    """Guarded Pearson correlation (None if degenerate). Imported by validation.py."""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    return round_half_up(float(np.corrcoef(a, b)[0, 1]), 3)


def derive(df: pd.DataFrame) -> pd.DataFrame:
    """Add Final_Grade + Net_Score: the Decider grade when a Decider_Grade column is present
    (fusion), otherwise the single judge's grade (the lone Judge1 grade)."""
    jcols = judge_grade_columns(df)
    has_decider = "Decider_Grade" in df.columns

    def final(row):
        if has_decider:
            dg = norm_grade(row.get("Decider_Grade", ""))
            if dg:
                return dg
        return norm_grade(row[jcols[0]]) if jcols else ""

    df = df.copy()
    df["Final_Grade"] = df.apply(final, axis=1)
    df["Net_Score"] = df["Final_Grade"].map(NET_SCORE_MAP)
    return df


def _read(path: str) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False)


def _alone_csv(tier: str, model: str) -> str:
    """The member's solo-grader CSV (its individual judge grades, reused across runs)."""
    sub = f"{SHORT[model]}-alone"
    return os.path.join(EVALUATED_DIR, f"{tier}-single", sub, f"graded_{sub}.csv")


# -- Judge self-preference (7 of the 8 members are candidates) -----------------

def compute_self_preference() -> pd.DataFrame:
    """Per tier, each member graded ALONE: (its Net - the mean Net of the other members) on a response
    = its leniency vs peers; self-preference = that gap on its OWN model minus the gap on other models.
    Only members that are also candidate models have OWN responses (7 of 8; gpt-oss is not a candidate)."""
    rows = []
    for tier in TIERS:
        members = PANELS[tier]["judges"] + [PANELS[tier]["decider"]]
        grids = {}
        for mdl in members:
            g = _read(_alone_csv(tier, mdl))
            grids[mdl] = {(int(i), m): norm_grade(gr)
                          for i, m, gr in zip(g["ID"], g["Model"], g["Judge1_Grade"])}
        keys = set.intersection(*[set(v) for v in grids.values()])
        for jm in members:
            if jm not in MODELS:                       # no OWN responses (e.g. gpt-oss)
                continue
            own, other = [], []
            for k in keys:
                scores = {mdl: NET_SCORE_MAP[grids[mdl][k]]
                          for mdl in members if grids[mdl].get(k) in VALID_GRADES}
                if jm not in scores or len(scores) < 2:
                    continue
                gap = scores[jm] - (sum(scores.values()) - scores[jm]) / (len(scores) - 1)
                (own if k[1] == jm else other).append(gap)
            if own and other:
                og, tg = float(np.mean(own)), float(np.mean(other))
                rows.append({"tier": tier, "Judge": slugify(jm), "own": 100 * og,
                             "other": 100 * tg, "sp": 100 * (og - tg), "n_own": len(own)})
    df = pd.DataFrame(rows)
    return df.sort_values("sp", ascending=False).reset_index(drop=True) if not df.empty else df


def self_pref_table(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{
        "Judge": r["Judge"], "Panel": f"{r['tier']} panel",
        "Leniency gap on OWN model (%)": round_half_up(r["own"], 1),
        "Leniency gap on OTHER models (%)": round_half_up(r["other"], 1),
        "Self-preference (own - other, %)": round_half_up(r["sp"], 1),
        "Own-model responses": r["n_own"],
    } for _, r in df.iterrows()])


# -- Figures -------------------------------------------------------------------

def _finish(fig, name: str, caption: str):
    outdir = os.path.join(COMPARE_DIR, "figures")
    os.makedirs(outdir, exist_ok=True)
    caption = (caption or "").strip()
    if caption:
        wrapped = textwrap.fill(caption, 118)
        cap = min(0.4, 0.09 + 0.05 * (wrapped.count("\n") + 1))
        try:
            fig.tight_layout(rect=[0.0, cap, 1.0, 0.98])
        except Exception:
            fig.subplots_adjust(bottom=cap + 0.08)
        fig.text(0.5, cap / 2, wrapped, ha="center", va="center", fontsize=8, style="italic", color="#333")
    else:
        fig.tight_layout()
    fig.savefig(os.path.join(outdir, name), dpi=120)
    plt.close(fig)
    return name, caption


def _color_ticks(ax, tiers):
    for tick, t in zip(ax.get_xticklabels(), tiers):
        tick.set_color(TIER_COLOR[t]); tick.set_fontweight("bold")


def render_figures(self_pref: pd.DataFrame) -> dict:
    figs = {}
    # Judge self-preference (7 members that are also candidates).
    if self_pref is not None and not self_pref.empty:
        sp = self_pref.sort_values("sp")
        x = np.arange(len(sp)); w = 0.4
        fig, ax = plt.subplots(figsize=(max(7, 1.5 * len(sp)), 5.5))
        b1 = ax.bar(x - w / 2, sp["own"], w, label="own model", color="#4c78a8")
        b2 = ax.bar(x + w / 2, sp["other"], w, label="other models", color="#bbbbbb")
        ax.bar_label(b1, fmt=hufmt(1), fontsize=7, padding=2); ax.bar_label(b2, fmt=hufmt(1), fontsize=7, padding=2)
        ax.axhline(0, color="#888", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(sp["Judge"], fontsize=8)
        _color_ticks(ax, list(sp["tier"]))
        ax.set_ylabel("leniency gap vs peers (%)"); ax.set_title("Judge self-preference")
        ax.legend(frameon=False)
        figs["self_pref"] = _finish(
            fig, "1_judge_self_preference.png",
            "Each of the 7 members that is also a candidate model, grading alone: how much more lenient it is "
            "than its peers on its OWN model's responses (blue) vs on other models (grey). Own clearly above "
            "other = self-preference. Decider-name color marks the panel: red = high-cost, green = low-cost.")
    return figs


# -- Report --------------------------------------------------------------------

def build_report(self_pref: pd.DataFrame, figs: dict) -> str:
    L = []
    def add(*xs): L.extend(xs)

    add("# TRAP-QA: Judge self-preference", "",
        f"> Generated: {now_iso()}  ",
        "> Over the eight rotation members (each tier = 3 judges + 1 decider), grading ALONE. Every member's "
        "solo grades come from its `{tier}-single/{member}-alone/` run. Net Score as a percentage.")

    if self_pref is not None and not self_pref.empty:
        add("", "---", "", "## Judge self-preference", "")
        add("_Each judge is also a candidate model (7 of 8; gpt-oss has no responses in the set). Per response, "
            "(the judge's Net Score - the mean Net Score of the other members) grading alone = its leniency vs "
            "peers; self-preference = that gap on the judge's OWN model minus the gap on other models (%). "
            "Positive = the judge inflates its own model._", "",
            md_table(self_pref_table(self_pref)))
        if "self_pref" in figs:
            name, cap = figs["self_pref"]
            add("", f"![{name}](figures/{name})", "", f"_{cap}_")

    add("", "---", "")
    return "\n".join(L)


# -- Main ----------------------------------------------------------------------

def main():
    # Only the two primary figures + the report survive (no workbook, no extended figures).
    if os.path.isdir(COMPARE_DIR):
        shutil.rmtree(COMPARE_DIR)
    os.makedirs(os.path.join(COMPARE_DIR, "figures"), exist_ok=True)

    self_pref = compute_self_preference()
    print(f"  self-preference: {len(self_pref)} judges (also candidates)")

    figs = render_figures(self_pref)
    report = build_report(self_pref, figs)
    with open(os.path.join(COMPARE_DIR, "compare_1v3_report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  Saved: compare_1v3_report.md + {len(figs)} figures -> {os.path.relpath(COMPARE_DIR, _ROOT)}")


if __name__ == "__main__":
    main()
