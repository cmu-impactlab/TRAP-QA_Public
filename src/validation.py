"""
validation.py - TRAP-QA human validation (human vs LLM-judge)
=============================================================
Compares the LLM-judge grades (every judge -- grading solo or fusing its jury) against human grading of the same (question, model)
responses, to validate the LLM-as-judge leaderboard and see whose grades best align with the
human grading.

Input: the self-contained human-evaluation bundle (newest is picked automatically)
    data/human_evaluation/**/result.json
which carries the human grading (humanItems), the judge configurations
(evaluationConfigurations) and each item's grade under every one of them
(evaluationSources), plus the full population grid (fullRows.evaluationGrades).

CAVEAT: the human set is a DESIGNED, STRATIFIED sample (30 items per model, proportional
per category, over-sampling incorrect/partial/solo-fused divergence). Raw pooled alignment is
therefore biased; per-stratum (conditional) alignment is reported alongside it.

Outputs (into data/validation/):
    validation.xlsx        - one workbook
    validation_report.md   - human-readable narrative
    figures/               - PNGs (secondary ones under figures/extended/)

Usage:
    python src/validation.py
"""

import os
import re
import glob
import json
import argparse
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns

from config import NET_SCORE_MAP
from analyze import (
    VALID_GRADES, now_iso, slugify, md_table, write_sheet, norm_grade, _cohen_kappa, round_half_up, hufmt, hu_round,
)
from compare_1v3 import _pearson

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HUMAN_DIR = os.path.join(_ROOT, "data", "human_evaluation")
VAL_DIR = os.path.join(_ROOT, "data", "validation")

TIERS = ("high-cost", "low-cost")
TIER_BY_COST = {"high": "high-cost", "low": "low-cost"}   # bundle costTier -> the report's panel wording
PANEL_COLOR = {"high-cost": "#dc2626", "low-cost": "#15803d"}   # per-panel accent (red / green)


def _safe(s: str) -> str:
    """A filesystem-safe slug for a judge label (handles the '/', spaces and dots in fusion names)."""
    return re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-")


# -- Loading -------------------------------------------------------------------

def newest_bundle(explicit: str | None = None) -> str:
    if explicit:
        path = os.path.abspath(explicit)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Human-eval bundle not found: {path}")
        return path
    files = glob.glob(os.path.join(HUMAN_DIR, "**", "result.json"), recursive=True)
    if not files:
        raise FileNotFoundError(f"No human-eval bundle (result.json) under {HUMAN_DIR}")
    return max(files, key=os.path.getmtime)


def _norm_config(c: dict) -> dict:
    """One evaluationConfigurations entry -> the naming the report/figures use.

    An individual judge is labelled by its model slug ('claude-opus-4.8'); a jury
    fusion by '{tier} jury / {model slug} decider'."""
    tier = TIER_BY_COST.get(str(c.get("costTier", "")).lower(), str(c.get("costTier", "")))
    slug, fusion = slugify(c.get("model", "")), c.get("kind") == "juryFusion"
    return {"key": c["key"], "tier": tier, "model": c.get("model", ""), "slug": slug,
            "run": c.get("run"), "fusion": fusion,
            "label": f"{tier} jury / {slug} decider" if fusion else slug}


def _avg_col(cfg: dict) -> str:
    """Column holding a fusion's average-pooled panel-member grade (mean Net Score -> nearest grade)."""
    return f"{cfg['label']} [avg-pool]"


def load_human(bundle_path: str | None = None):
    """Parse the newest bundle into a tidy per-item DataFrame plus metadata, the judge
    configurations and population context.

    Every entry in the bundle's `evaluationConfigurations` (each judge grading solo and each jury fusion) becomes one grade column, read straight from the item's
    `evaluationSources` -- no run CSVs are joined. Each fusion additionally gets an
    average-pooled column built from that fusion's own panel-member grades. Population context
    (per-config solo-fused divergence, category sizes) comes from `fullRows.evaluationGrades`."""
    path = newest_bundle(bundle_path)
    d = json.load(open(path, encoding="utf-8"))
    configs = [_norm_config(c) for c in d.get("evaluationConfigurations", [])]
    solo_key = {c["slug"]: c["key"] for c in configs if not c["fusion"]}   # model -> its alone config

    rows = []
    for h in d["humanItems"]:
        rec = {"ID": int(h["questionId"]), "Model": slugify(h["model"]),
               "Category": str(h.get("category", "")),
               "Human": norm_grade(h["humanGrade"]),
               "samplingGrade": str(h.get("samplingGrade", ""))}
        es = h.get("evaluationSources", {}) or {}
        for c in configs:
            s = es.get(c["key"], {}) or {}
            rec[c["label"]] = norm_grade(s.get("finalGrade", ""))
            if c["fusion"]:
                rec[_avg_col(c)] = _avg_pool([j.get("grade", "") for j in s.get("judges", [])])
        rows.append(rec)

    cat_q, seen_q, pop_rc, pop_n = {}, set(), {}, 0
    for f in d.get("fullRows", []):
        q = f.get("questionId")
        if q not in seen_q:
            seen_q.add(q)
            cat = str(f.get("category", "")).strip()
            if cat:
                cat_q[cat] = cat_q.get(cat, 0) + 1
        eg = f.get("evaluationGrades", {}) or {}
        pop_n += 1
        for c in configs:                       # population divergence: solo grade vs its fusion
            if not c["fusion"]:
                continue
            solo, fused = eg.get(solo_key.get(c["slug"], "")), eg.get(c["key"])
            if solo and fused and solo != fused:
                pop_rc[c["slug"]] = pop_rc.get(c["slug"], 0) + 1
    pop = {"total_questions": len(seen_q) or int(pd.DataFrame(rows)["ID"].nunique()),
           "cells": pop_n, "rolechange": pop_rc, "cat_questions": cat_q}
    return pd.DataFrame(rows), d.get("metadata", {}), configs, pop, path


# -- Alignment primitive -------------------------------------------------------

def agree_stats(llm, human) -> dict:
    a, h = llm.map(norm_grade), human.map(norm_grade)
    mask = a.ne("") & h.ne("")
    a, h = a[mask], h[mask]
    n = len(a)
    if not n:
        return None
    an = a.map(NET_SCORE_MAP).to_numpy(dtype=float)
    hn = h.map(NET_SCORE_MAP).to_numpy(dtype=float)
    kappa = _cohen_kappa(list(a), list(h))
    return {
        "N": n,
        "Match %": round_half_up(100 * float((a.values == h.values).mean()), 1),
        "Cohen kappa": round_half_up(kappa, 3) if kappa == kappa else None,
        "Net Pearson": _pearson(an, hn),
    }


# -- A. Per-judge alignment ---------------------------------------------------

def solo_fusion_pairs(configs):
    """(tier, model slug, solo label, fused label) for every jury fusion whose model also has an
    individual configuration -- the alone-vs-fused pairing every per-judge table is built on."""
    solo = {c["slug"]: c["label"] for c in configs if not c["fusion"]}
    return [(c["tier"], c["slug"], solo[c["slug"]], c["label"])
            for c in configs if c["fusion"] and c["slug"] in solo]


def all_judges(df, configs):
    """Every judge comparable against the human grading, as (df, ordered_labels): each judge grading solo
    first, then every jury fusion. All of them are already columns on df (the
    bundle carries a grade per configuration), so nothing is joined here."""
    indiv = [c["label"] for c in configs if not c["fusion"] and c["label"] in df.columns]
    fusions = [c["label"] for c in configs if c["fusion"] and c["label"] in df.columns]
    missing = [c["label"] for c in configs if c["label"] not in df.columns]
    if missing:
        print(f"  NOTE: {len(missing)} configuration(s) absent from the bundle: {', '.join(missing)}")
    return df, indiv + fusions


def compute_alignment(df, judges) -> pd.DataFrame:
    rows = []
    for g in judges:
        if g not in df.columns:
            continue
        st = agree_stats(df[g], df["Human"])
        if st:
            kind = "Jury fusion" if " jury / " in g else "Solo"
            rows.append({"Judge": g, "Kind": kind, **st})
    return pd.DataFrame(rows).sort_values("Match %", ascending=False,
                                          na_position="last").reset_index(drop=True)


def compute_confusion(df, config) -> pd.DataFrame:
    g = df[df[config].isin(VALID_GRADES) & df["Human"].isin(VALID_GRADES)]
    conf = (pd.crosstab(g[config], g["Human"])
            .reindex(index=list(VALID_GRADES), columns=list(VALID_GRADES), fill_value=0))
    conf.index.name = f"{config} \\ human"
    conf["Total (LLM)"] = conf.sum(axis=1)
    conf.loc["Total (human)"] = conf.sum(axis=0)
    return conf


# -- Composition + conditional alignment ---------------------------------------

def compute_composition(df, total_q, configs) -> pd.DataFrame:
    nm, nq, n = int(df["Model"].nunique()), int(df["ID"].nunique()), len(df)
    rows = [
        {"Field": "Human items graded (N)", "Value": n},
        {"Field": "Models covered", "Value": f"{nm}  ({round_half_up(n / max(1, nm))} items/model)"},
        {"Field": "Question coverage", "Value": f"{nq} / {total_q}  ({round_half_up(100 * nq / total_q, 0):.0f}%)"},
    ]
    # Sample (not population) human-grade distribution, with % so it is not read as population.
    for g in VALID_GRADES:
        cnt = int((df["Human"] == g).sum())
        rows.append({"Field": f"Sample human grading = {g}",
                     "Value": f"{cnt}  ({round_half_up(100 * cnt / n, 1):.1f}%)"})

    # Results-based: fraction of the sample where a judge's solo and fused grades diverge (ANY of the 8)
    # (its solo grade != its fused grade).
    rc = pd.Series(False, index=df.index)
    for _tier, _slug, single, fusion in solo_fusion_pairs(configs):
        if single in df.columns and fusion in df.columns:
            valid = df[single].isin(VALID_GRADES) & df[fusion].isin(VALID_GRADES)
            rc |= valid & (df[single] != df[fusion])
    k = int(rc.sum())
    rows.append({"Field": "Any solo/fused divergence (across the 8 judges)",
                 "Value": f"{k}  ({round_half_up(100 * k / n, 1):.1f}%)"})
    return pd.DataFrame(rows)


def compute_category_coverage(df, cat_questions) -> pd.DataFrame:
    g = df[df["Category"].astype(str).str.strip() != ""]
    n, total_q = len(df), max(1, sum(cat_questions.values()))
    rows = []
    for cat, sub in g.groupby("Category"):
        popq = int(cat_questions.get(cat, 0))
        rows.append({"Category": cat, "Sample items": len(sub), "Sample %": round_half_up(100 * len(sub) / n, 1),
                     "Population questions": popq, "Population %": round_half_up(100 * popq / total_q, 1)})
    return pd.DataFrame(rows).sort_values("Sample items", ascending=False).reset_index(drop=True)


# -- Solo-vs-fused divergence (per judge) ------------------------------

def _count_pct(count, denom):
    return f"{int(count)}  ({round_half_up(100 * count / denom, 0):.0f}%)" if denom else str(int(count))


def compute_role_comparison(df, configs):
    """Per judge (8) over ALL its graded items: the full solo-vs-fused-vs-human count
    breakdown -- both match / only solo / only fused / neither (partition N) + the divergence count.
    Returns a list of per-judge count dicts (the source for the per-judge table and the figure)."""
    out = []
    for tier, slug, solo, fused in solo_fusion_pairs(configs):
        if solo not in df.columns or fused not in df.columns:
            continue
        g = df[df[solo].isin(VALID_GRADES) & df[fused].isin(VALID_GRADES) & df["Human"].isin(VALID_GRADES)]
        n = len(g)
        if not n:
            continue
        sm, pm = g[solo] == g["Human"], g[fused] == g["Human"]
        out.append({"tier": tier, "decider": slug, "N": n,
                    "changed": int((g[solo] != g[fused]).sum()),
                    "both": int((sm & pm).sum()), "only_s": int((sm & ~pm).sum()),
                    "only_p": int((pm & ~sm).sum()), "neither": int((~sm & ~pm).sum())})
    return out


def role_decider_table(rc) -> pd.DataFrame:
    """The full per-judge table (report + workbook): counts over all N items (both/only-solo/only-fused/neither
    partition N) + the divergence count."""
    return pd.DataFrame([{
        "Tier": s["tier"], "Judge": s["decider"], "N": s["N"],
        "Both match human": s["both"],
        "Diverged n (solo≠fused)": _count_pct(s["changed"], s["N"]),
        "Only solo matches": s["only_s"],
        "Only fused matches": s["only_p"], "Neither matches": s["neither"],
    } for s in rc]).sort_values(["Tier", "Judge"]).reset_index(drop=True)


def role_diverge_fig(rc):
    """Per judge that has divergent items (solo grade != fused grade): the % of those items
    where human grading matched the solo grade / the fused grade / neither -- the three stacked shares
    the figure plots, one bar per judge."""
    out = []
    for s in rc:
        if not s["changed"]:
            continue
        nei = s["changed"] - s["only_s"] - s["only_p"]
        out.append({"tier": s["tier"], "decider": s["decider"],
                    "solo": 100 * s["only_s"] / s["changed"],
                    "fused": 100 * s["only_p"] / s["changed"],
                    "neither": 100 * nei / s["changed"]})
    return out


# -- Fused vs solo alignment, per judge ---------------------------------------

def compute_panel_vs_single(df, configs) -> pd.DataFrame:
    """Per judge (8): its alignment with human grading, grading solo vs fusing its jury (as decider)."""
    rows = []
    for tier, slug, solo, fusion in solo_fusion_pairs(configs):
        if solo not in df.columns or fusion not in df.columns:
            continue
        s, p = agree_stats(df[solo], df["Human"]), agree_stats(df[fusion], df["Human"])
        if not (s and p):
            continue
        sk, pk = s["Cohen kappa"], p["Cohen kappa"]
        rows.append({"Tier": tier, "Judge": slug, "N": s["N"],
                     "Solo Match %": s["Match %"], "Fused Match %": p["Match %"],
                     "Delta Match (fused - solo)": round_half_up(p["Match %"] - s["Match %"], 1),
                     "Solo kappa": sk, "Fused kappa": pk,
                     "Delta kappa (fused - solo)": round_half_up((pk or 0) - (sk or 0), 3)})
    return pd.DataFrame(rows).sort_values(["Tier", "Judge"]).reset_index(drop=True)


def compute_category(df, judges) -> pd.DataFrame:
    """Per (category, judge) alignment for ALL 16 judges (8 solo + 8 fusion), long form:
    match % + Cohen kappa. The detailed per-config XLSX view."""
    rows = []
    for cat, g in df.groupby("Category"):
        if not str(cat).strip():
            continue
        for gr in judges:
            if gr not in g.columns:
                continue
            st = agree_stats(g[gr], g["Human"])
            if st:
                rows.append({"Category": cat, "Judge": gr,
                             "Kind": "Jury fusion" if " jury / " in gr else "Solo",
                             "N": len(g), "Match %": st["Match %"], "Cohen kappa": st["Cohen kappa"]})
    return pd.DataFrame(rows)


def compute_category_means(df, fusion_labels, indiv_labels) -> pd.DataFrame:
    """Per category, the mean % of grades matching human grading, for the jury fusions and the judges grading solo
    (each grading solo) -- the two series the overlapping category bars draw."""
    def mean_match(g, cols):
        vals = [st["Match %"] for c in cols if c in g.columns and (st := agree_stats(g[c], g["Human"]))]
        return round_half_up(float(np.mean(vals)), 1) if vals else None
    rows = []
    for cat, g in df.groupby("Category"):
        if not str(cat).strip():
            continue
        rows.append({"Category": cat, "N": len(g),
                     "Fusion mean %": mean_match(g, fusion_labels),
                     "Solo mean %": mean_match(g, indiv_labels)})
    return pd.DataFrame(rows).sort_values("Fusion mean %").reset_index(drop=True)


# -- Report --------------------------------------------------------------------

CAVEAT = ("_Designed, stratified sample: 30 items per model, over-sampling incorrect / partial / "
          "solo-fused divergence._")


_NET_TO_GRADE = {1: "correct", 0: "partial", -1: "incorrect"}


def _avg_pool(grades) -> str:
    """Average pooling of panel-member grades: their mean Net Score rounded to the nearest grade."""
    nets = [NET_SCORE_MAP[g] for g in (norm_grade(x) for x in grades) if g in VALID_GRADES]
    if not nets:
        return ""
    return _NET_TO_GRADE[max(-1, min(1, int(round_half_up(sum(nets) / len(nets), 0))))]


def compute_fusion_vs_average(df, configs) -> pd.DataFrame:
    """Per jury fusion: how well the fused (decider) grade aligns with human grading vs average pooling of that
    fusion's own three panel members (their mean Net Score rounded to a grade), over the sampled cells.
    Both columns come from the bundle. Sorted by fusion alignment (descending)."""
    rows = []
    for c in configs:
        if not c["fusion"]:
            continue
        fus, avg = c["label"], _avg_col(c)
        if fus not in df.columns or avg not in df.columns:
            continue
        g = df[df["Human"].isin(VALID_GRADES) & df[fus].isin(VALID_GRADES) & df[avg].isin(VALID_GRADES)]
        if g.empty:
            continue
        fus_p = round_half_up(100 * (g[fus] == g["Human"]).mean(), 1)
        avg_p = round_half_up(100 * (g[avg] == g["Human"]).mean(), 1)
        rows.append({"Tier": c["tier"], "Decider": c["slug"], "N": len(g),
                     "Fusion match %": fus_p, "Average-pool match %": avg_p,
                     "Delta (fusion - average)": round_half_up(fus_p - avg_p, 1)})
    return pd.DataFrame(rows).sort_values("Fusion match %", ascending=False).reset_index(drop=True)


def build_report(bundle, comp, cat_cov, alignment, pvs, role_full, cat, cat_means, fva, figures=None):
    L = []
    def add(*xs): L.extend(xs)

    # Primary figures are embedded in the section they illustrate (tagged via finish(section=...)),
    # flushed when the next section starts and again on the way out.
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

    add("# TRAP-QA: Human Validation", "",
        f"> Generated: {now_iso()}",
        f"> Human bundle: `{os.path.relpath(bundle, _ROOT)}`  ",
        "> For each LLM judge -- grading solo or fusing its jury -- the "
        "**% of grades matching human grading** (its alignment with human grading).")

    sec("Sample composition")
    add("_Proportional-stratified sample: 30 items per model, proportional per category, balanced "
        "across questions._", "", CAVEAT, "", md_table(comp),
        "", "**Category coverage** (Sample % ≈ Population % ⇒ proportional per category)", "",
        md_table(cat_cov))

    align_cols = ["Judge", "Kind", "N", "Match %"]
    fva_cols = ["Tier", "Decider", "N", "Fusion match %", "Average-pool match %", "Delta (fusion - average)"]
    sec("Alignment with human grading (per judge)")
    add("_Every judge's **% of grades matching human grading**: each panel's four judges grading solo "
        "and every rotation fusion ('{tier} jury / {decider} decider')._", "",
        md_table(alignment[[c for c in align_cols if c in alignment.columns]]))
    add("", "_And per rotation config, how well the jury fusion (decider) aligns with human grading vs average "
        "pooling of its three other panel members -- the judge itself not among them -- (their mean Net Score "
        "rounded to the nearest grade), the third bar in the figure below. Positive delta = fusing beats averaging._", "",
        md_table(fva[[c for c in fva_cols if c in fva.columns]]))

    pvs_cols = ["Tier", "Judge", "N", "Solo Match %", "Fused Match %", "Delta Match (fused - solo)"]
    sec("Fused vs solo alignment (per judge)")
    add("_Per judge, its alignment with human grading, grading solo vs fusing its jury (as decider). Positive delta = "
        "fusing helps._", "",
        md_table(pvs[[c for c in pvs_cols if c in pvs.columns]]))

    sec("Where solo and fused grades diverge (per judge)")
    add("_Per judge, over all its graded items (N). Both match human / only-solo / only-fused / neither "
        "partition N by whether the solo and fused grades matched the human. Diverged n = items where the solo and "
        "fused grades differ (only-solo and only-fused fall entirely here); the figure above splits those diverged "
        "items by which grade human grading matched._", "", md_table(role_full))

    sec("Per-category alignment (across configs)")
    add("_Per category, the mean **% of grades matching human grading** for the 8 jury fusions vs the 8 judges "
        "grading solo. Fusion above solo = fusing the jury helps in that category._", "",
        md_table(cat_means))

    flush_figs()
    if pending:   # a figure tagged with a section that never rendered -- surface it, don't drop it
        print(f"  NOTE: primary figure(s) with no matching report section: "
              f"{{{', '.join(f'{k}: {[n for n, _ in v]}' for k, v in pending.items())}}}")
    add("", "---", "")
    return "\n".join(L)


# -- Figures -------------------------------------------------------------------

def render_figures(alignment, role_fig, cat_means, confusions, fva):
    outdir = os.path.join(VAL_DIR, "figures")
    extdir = os.path.join(outdir, "extended")
    os.makedirs(extdir, exist_ok=True)
    for d in (outdir, extdir):
        for f in os.listdir(d):
            if f.lower().endswith(".png"):
                try:
                    os.remove(os.path.join(d, f))
                except OSError:
                    pass
    sns.set_theme(style="whitegrid", font_scale=0.9)
    index = []

    def finish(fig, name, caption, extended=False, section=None, tight=True, cx=0.5):
        # A caption is only worth carrying when it adds background the figure cannot show
        # on its own; pass "" for figures that would merely restate the metric. Pass tight=False
        # for figures whose left/right margins are hand-set (e.g. off-axis braces/annotations);
        # tight_layout would otherwise clip them.
        caption = (caption or "").strip()
        if caption:
            wrapped = "\n".join(textwrap.fill(ln, 118) for ln in caption.split("\n"))   # honor hard breaks
            # size the caption band by physical inches, not a fraction -- else tall figures over-reserve
            # a big blank strip between the axes and the caption.
            cap = min(0.40, (0.28 + 0.17 * (wrapped.count("\n") + 1)) / fig.get_figheight())
            if tight:
                try:
                    fig.tight_layout(rect=[0.0, cap, 1.0, 0.98])
                except Exception:
                    fig.subplots_adjust(bottom=cap + 0.08)
            else:
                fig.subplots_adjust(bottom=cap + 0.06)   # reserve caption band; keep manual L/R margins
            fig.text(cx, cap / 2, wrapped, ha="center", va="center", fontsize=8, style="italic", color="#333")
        elif tight:
            try:
                fig.tight_layout()
            except Exception:
                pass
        relname = os.path.join("extended", name) if extended else name
        fig.savefig(os.path.join(extdir if extended else outdir, name), dpi=120)
        plt.close(fig)
        index.append((relname, caption, extended, section))

    bb = dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75)

    L, R = 0.17, 0.965   # grid left/right margins; the title centers on the grid, like the axis label

    def tier_split(rows, tier_of, label_of, draw, legend, xlabel, main_title, fname, caption,
                   section, ncol=2, top=0.855, suptitle_y=0.965, hspace=0.32, legend_dy=-0.08, row_h=0.44):
        """One horizontal-bar grid per panel (high-cost on top, low-cost below), each subtitled
        '<tier> panel' (centered), so the two separate juries read as two separate grids.
        `draw(ax, g, yy)` renders the figure-specific bars for one panel's rows; the legend sits
        snug in the gap under the top grid, right-aligned to the grid."""
        groups = [(t, [r for r in rows if tier_of(r) == t]) for t in ("high-cost", "low-cost")]
        groups = [(t, g) for t, g in groups if g]
        counts = [len(g) for _, g in groups]
        fig, axes = plt.subplots(len(groups), 1, sharex=True,
                                 figsize=(8.8, 2.5 + row_h * sum(counts)),
                                 gridspec_kw={"height_ratios": counts})
        axes = np.atleast_1d(axes)
        for ax, (t, g) in zip(axes, groups):
            yy = np.arange(len(g))
            draw(ax, g, yy)
            ax.set_yticks(yy); ax.set_yticklabels([label_of(r) for r in g])
            for tick in ax.get_yticklabels():
                tick.set_color(PANEL_COLOR[t]); tick.set_fontweight("bold")
            ax.set_ylim(-0.65, len(g) - 0.35); ax.set_xlim(0, 100)
            ax.tick_params(length=0)
            ax.set_title(f"{t} panel", loc="center", fontsize=10, fontweight="bold",
                         color=PANEL_COLOR[t], pad=6)
        axes[-1].set_xlabel(xlabel)
        # Legend tucked into the gap just under the top grid, right-aligned to the grid.
        if len(axes) > 1:
            axes[0].legend(handles=legend, frameon=False, fontsize=8, ncol=ncol,
                           loc="upper right", bbox_to_anchor=(1.0, legend_dy), borderaxespad=0)
        else:
            axes[0].legend(handles=legend, frameon=False, fontsize=8, ncol=ncol, loc="lower right")
        # Center the title on the grid (like the axis label / subtitles), not on the figure.
        fig.suptitle(main_title, x=(L + R) / 2, y=suptitle_y, fontsize=12)
        fig.subplots_adjust(left=L, right=R, top=top, hspace=hspace)
        finish(fig, fname, caption, section=section, tight=False, cx=(L + R) / 2)

    # 1. Per judge, split by panel: three overlapping bars -- its jury fusion (as decider), the same
    #    model grading solo, and average pooling of its 3 panel members -- each vs human grading.
    ind = (alignment[alignment["Kind"] == "Solo"].set_index("Judge")["Match %"].to_dict()
           if not alignment.empty and "Kind" in alignment.columns else {})
    if fva is not None and not fva.empty and ind:
        rows = []
        for _, r in fva.iterrows():
            solo = ind.get(r["Decider"])
            if solo is None:
                continue
            rows.append({"judge": r["Decider"], "tier": r["Tier"], "fusion": r["Fusion match %"],
                         "solo": solo, "average": r["Average-pool match %"]})
        merged = pd.DataFrame(rows).sort_values("fusion").reset_index(drop=True)
        if not merged.empty:
            def draw_fsa(ax, g, yy):
                fus = [r["fusion"] for r in g]; sol = [r["solo"] for r in g]; avg = [r["average"] for r in g]
                ax.barh(yy, fus, height=0.58, color="#4c78a8")   # fusion  (widest)
                ax.barh(yy, sol, height=0.40, color="#e0a106")   # solo    (medium)
                ax.barh(yy, avg, height=0.22, color="#c0629b")   # average (narrowest)
                for i, (fv, sv, av) in enumerate(zip(fus, sol, avg)):
                    ax.text(fv + 0.8, i + 0.24, f"{round_half_up(fv, 1):.1f}", va="center", ha="left",
                            fontsize=7, color="#33566e", bbox=bb)
                    ax.text(sv + 0.8, i, f"{round_half_up(sv, 1):.1f}", va="center", ha="left",
                            fontsize=7, color="#8a6400", bbox=bb)
                    ax.text(av + 0.8, i - 0.24, f"{round_half_up(av, 1):.1f}", va="center", ha="left",
                            fontsize=7, color="#7a3d63", bbox=bb)

            mf = round_half_up(merged["fusion"].mean(), 1)
            ms = round_half_up(merged["solo"].mean(), 1)
            ma = round_half_up(merged["average"].mean(), 1)
            tier_split(
                merged.to_dict("records"), lambda r: r["tier"], lambda r: r["judge"], draw_fsa,
                [Patch(color="#4c78a8", label="fusing its jury (as decider)"),
                 Patch(color="#e0a106", label="grading alone (solo)"),
                 Patch(color="#c0629b", label="average-pooled (other 3)")],
                "grades matching human grading (%)",
                "Alignment with human grading: fusion vs solo vs average pooling",
                "1_fusion_vs_solo_vs_average.png",
                "One position per judge, split by panel. Widest to narrowest bar: the judge fusing its jury (as "
                "decider), the same judge grading alone (solo), and average pooling of its 3 other panel members' "
                "grades (the judge itself not among them) -- each vs human grading. "
                f"Across the {len(merged)} judges, mean alignment is {mf:.1f}% fused vs {ms:.1f}% solo vs "
                f"{ma:.1f}% average-pooled.\n"
                "Average pooling likely trails solo for two reasons: the grade is ternary (correct / partial / "
                "incorrect), so a single misgrade among the three members swings the mean sharply; and the average "
                "is over the 3 peers only, so when the judge is the panel's strongest member the average reflects "
                "only its weaker peers.",
                section="Alignment with human grading (per judge)",
                ncol=3, hspace=0.42, legend_dy=-0.06, row_h=0.62)

    # 2. On divergent items (a judge's solo grade != its fused grade), the share where human grading
    #    matched the solo grade / the fused grade / neither -- one stacked bar per judge, split by panel.
    if role_fig:
        seg = [("human matched solo grade", "solo", "#7c3aed"),
               ("human matched fused grade", "fused", "#0891b2"),
               ("neither", "neither", "#94a3b8")]

        def draw2(ax, g, yy):
            left = np.zeros(len(g))
            for _lab, key, col in seg:
                vals = np.array([r[key] for r in g], dtype=float)
                b = ax.barh(yy, vals, left=left, height=0.7, color=col)
                ax.bar_label(b, labels=[f"{round_half_up(v, 0):.0f}%" if v >= 8 else "" for v in vals],
                             label_type="center", color="white", fontsize=8)
                left += vals

        tier_split(
            sorted(role_fig, key=lambda r: r["fused"]), lambda r: r["tier"], lambda r: r["decider"], draw2,
            [Patch(color=col, label=lab) for lab, _k, col in seg],
            "% of that judge's divergent items",
            "On items where a judge's solo and fused grades diverge:\nwhich grade did human grading match?",
            "2_role_support.png",
            "One stacked bar per judge, split by panel, over its items where the solo grade and the "
            "fused grade diverge: the share where human grading matched the solo grade, the fused grade, or neither.",
            section="Where solo and fused grades diverge (per judge)",
            ncol=3, top=0.80, suptitle_y=0.955, hspace=0.52, legend_dy=-0.05)

    # 3. Per-category alignment: mean over the 8 fusions vs the 8 solos, overlapped per category.
    if cat_means is not None and not cat_means.empty:
        d = cat_means.dropna(subset=["Fusion mean %"]).reset_index(drop=True)
        y = np.arange(len(d))
        fig, ax = plt.subplots(figsize=(9, max(4.5, 0.6 * len(d))))
        ax.barh(y, d["Fusion mean %"], height=0.62, color="#4c78a8", label="jury fusions")
        ax.barh(y, d["Solo mean %"], height=0.28, color="#e0a106", label="judges (solo)")
        bb = dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75)
        for i, (fv, sv) in enumerate(zip(d["Fusion mean %"], d["Solo mean %"])):
            ax.text(fv + 0.6, i + 0.16, f"{round_half_up(fv, 1):.1f}", va="center", ha="left",
                    fontsize=7, color="#33566e", bbox=bb)
            if sv is not None:
                ax.text(sv + 0.6, i - 0.16, f"{round_half_up(sv, 1):.1f}", va="center", ha="left",
                        fontsize=7, color="#8a6400", bbox=bb)
        ax.set_yticks(y); ax.set_yticklabels(d["Category"].astype(str))
        ax.set_xlim(0, 100); ax.set_xlabel("grades matching human grading (%)")
        ax.set_title("Per-category alignment: jury fusions vs solo judges")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        finish(fig, "3_category_alignment.png",
               "Per category, the mean alignment with the human grading of the 8 jury fusions (wide) vs the 8 judges "
               "grading solo (narrow). Wide past narrow = fusing the jury helps in that category.",
               section="Per-category alignment (across configs)")

    # 4. Confusion heatmaps -- one per judge (all 16: 8 judges grading solo + 8 jury fusions). Secondary.
    for judge, conf in confusions.items():
        c = conf.iloc[:3, :3].astype(float)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(hu_round(c, 0), annot=True, fmt=".0f", cmap="Blues", ax=ax, linewidths=.5, cbar_kws={"label": "items"})
        ax.set_xlabel("human grading"); ax.set_ylabel(f"{judge} grade")
        ax.set_title(f"{judge} vs human grading", fontsize=9)
        finish(fig, f"4_confusion_{_safe(judge)}.png",
               f"{judge}: for each human item, the LLM verdict (row) vs the human verdict (column). Off-diagonal "
               "cells are disagreements.", extended=True)

    return index


# -- Main ----------------------------------------------------------------------

def main():
    global VAL_DIR
    parser = argparse.ArgumentParser(description="TRAP-QA human validation")
    parser.add_argument("--bundle", default=None, help="Explicit immutable human-analysis bundle to analyse.")
    parser.add_argument("--output-dir", default=VAL_DIR, help="Directory for validation.xlsx, validation_report.md, and figures.")
    args = parser.parse_args()
    VAL_DIR = os.path.abspath(args.output_dir)
    os.makedirs(VAL_DIR, exist_ok=True)

    df, meta, configs, pop, bundle = load_human(args.bundle)
    df, judges = all_judges(df, configs)   # every judge in the bundle
    print(f"\nHuman bundle: {os.path.relpath(bundle, _ROOT)}")
    print(f"  {len(df)} human items | {df['ID'].nunique()}/{pop['total_questions']} questions x {df['Model'].nunique()} models")
    print(f"  human grading dist: {df['Human'].value_counts().to_dict()}")
    print(f"  {len(configs)} judge configurations | population divergence: {pop['rolechange']}")

    fusion_labels = [g for g in judges if " jury / " in g]
    indiv_labels = [g for g in judges if " jury / " not in g]
    comp = compute_composition(df, pop["total_questions"], configs)
    cat_cov = compute_category_coverage(df, pop["cat_questions"])
    alignment = compute_alignment(df, judges)
    pvs = compute_panel_vs_single(df, configs)                       # per judge: solo vs fused
    rc = compute_role_comparison(df, configs)                        # per-judge count breakdown
    role_full = role_decider_table(rc)                      # per-judge table (report + workbook)
    role_fig = role_diverge_fig(rc)                         # per-judge divergence split (figure)
    cat = compute_category(df, judges)                    # per (category, judge) for all 16
    cat_means = compute_category_means(df, fusion_labels, indiv_labels)   # per-category fusion vs solo mean
    fva = compute_fusion_vs_average(df, configs)                    # per config: jury fusion vs average pooling
    confusions = {g: compute_confusion(df, g) for g in judges}           # all 16 (8 solo + 8 fusion)

    # -- Workbook (keeps kappa/correlation + the secondary tables) ----------
    workbook = [
        ("Composition",   [("Sample composition (stratified)", comp, False),
                           ("Category coverage (sample vs population %)", cat_cov, False)]),
        ("Alignment",     [("Alignment with human grading per judge (16)", alignment, False),
                           ("Jury fusion vs average pooling per judge (the figure's 3rd bar)", fva, False)]),
        ("Panel_vs_Single", [("Solo vs fused per judge (match % + kappa)", pvs, False)]),
        ("Role_Comparison", [("Per-judge: solo vs fused vs human (all 8)", role_full, False)]),
        ("Categories",    [("Per (category, judge) alignment, all 16 (match % + kappa)", cat, False),
                           ("Per-category fusion-mean vs solo-mean", cat_means, False)]),
        ("Confusion",     [(f"{judge} vs human grading", conf, True) for judge, conf in confusions.items()]),
    ]
    xlsx_path = os.path.join(VAL_DIR, "validation.xlsx")
    written = []
    with pd.ExcelWriter(xlsx_path, engine="xlsxwriter") as writer:
        for name, blocks in workbook:
            if write_sheet(writer, name, blocks):
                written.append(name)
    print(f"  Saved: validation.xlsx  ->  {len(written)} sheets: {', '.join(written)}")

    # -- Report + figures ---------------------------------------------------
    # Figures first, so each primary figure can be embedded in its own report section.
    fig_index = render_figures(alignment, role_fig, cat_means, confusions, fva)
    report = build_report(bundle, comp, cat_cov, alignment, pvs, role_full, cat, cat_means, fva, figures=fig_index)
    if fig_index:
        n_ext = sum(1 for *_, ext, _s in fig_index if ext)
        print(f"  Saved: {len(fig_index)} figures ({n_ext} in extended/) -> figures/")

    with open(os.path.join(VAL_DIR, "validation_report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print("  Saved: validation_report.md")
    print("\nDone.")


if __name__ == "__main__":
    main()
