"""
Supplementary statistical analysis for the final grid (N=50, --system_hetero).

Computes the tests that the notebook / analyze_results.py do not produce,
following the project's analysis protocol:

    1. Descriptive stats with 95% t-based CI per cell
    2. Two-way ANOVA per dataset (strategy x alpha) with assumption checks
    3. Kruskal-Wallis per (dataset, alpha) + pairwise Mann-Whitney with Holm
    4. Mann-Whitney + Holm on simulated time-to-target (T)
    5. Robustness: B1 vs B1_lastK
    6. RM3 consistency: three-way ANOVA (strategy x alpha x dataset) on
       z-scored and rank-transformed metrics, strategy ordering per alpha,
       and Kendall tau between the 9 cell means of both datasets
    7. RM2 trade-off check: Spearman correlation between A1 and B1

Every table is written as CSV to notebooks/figures/results_system_n50/
(prefix "extra_").

Usage:
    python experiments/analysis_extra.py

Author: FL Experiment System
Date: 2026
"""

from __future__ import annotations
import sys
import warnings
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pingouin as pg
from scipy import stats

from experiments.analyze_results import load_all_results

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results_system"
OUT_DIR = PROJECT_ROOT / "notebooks" / "figures" / "results_system_n50"
NUM_CLIENTS = 50

STRATEGIES = ["random", "performance", "fairness"]
ALPHAS = [0.1, 0.5, 1.0]
DATASETS = ["mnist", "cifar10"]

# Metrics allowed in ANOVA (A2 / T are undefined for runs that miss the target).
ANOVA_METRICS = {
    "A1_global_accuracy": "A1",
    "A_auc_accuracy": "A_auc",
    "B1_accuracy_variance": "B1",
    "B2_gini_coefficient": "B2",
    "B1_lastK_accuracy_std": "B1_lastK",
    "B3_participation_fairness": "B3",
    "B4_jfi_quality": "B4q",
    "sim_total_time_seconds": "T_total",
}
# Direction used to order strategies (True = lower is better).
LOWER_IS_BETTER = {
    "A1": False, "A_auc": False, "B1": True, "B2": True, "B1_lastK": True,
    "B3": True, "B4q": False, "T_total": True,
}
DESCRIPTIVE_EXTRA = {"A2_rounds_to_target": "A2", "A2_time_to_target_seconds": "T"}
RM3_METRICS = ["A1", "A_auc", "B1", "B1_lastK", "B3", "B4q"]


def _p_col(table: pd.DataFrame) -> str:
    """pingouin names the p-value column 'p-unc' (old) or 'p_unc' (>=0.6)."""
    return [c for c in table.columns if c.lower().replace("-", "_") == "p_unc"][0]


def holm(pvalues):
    """Holm step-down adjustment; NaNs are passed through untouched."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(order) - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def load() -> pd.DataFrame:
    df = load_all_results(RESULTS_DIR)
    df = df[df["num_clients"] == NUM_CLIENTS].copy()
    df = df.rename(columns={**ANOVA_METRICS, **DESCRIPTIVE_EXTRA})
    counts = df.groupby(["dataset", "strategy", "alpha"]).size()
    if len(counts) != 18 or set(counts) != {5}:
        raise SystemExit(f"Expected 18 cells x 5 seeds, got:\n{counts}")
    return df


# ─── 1. Descriptive + 95% CI ──────────────────────────────────────────────

def descriptive(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in list(LOWER_IS_BETTER) + ["A2", "T"]:
        for (ds, st, a), g in df.groupby(["dataset", "strategy", "alpha"]):
            v = g[metric].dropna()
            n = len(v)
            row = {"metric": metric, "dataset": ds, "strategy": st, "alpha": a, "n": n,
                   "mean": v.mean() if n else np.nan, "std": v.std() if n > 1 else np.nan}
            if n > 1:
                half = stats.t.ppf(0.975, n - 1) * v.std() / np.sqrt(n)
                row.update(ci_low=row["mean"] - half, ci_high=row["mean"] + half)
            rows.append(row)
    return pd.DataFrame(rows)


# ─── 2. Two-way ANOVA per dataset + assumptions ────────────────────────────

def anova_two_way(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ds in DATASETS:
        sub = df[df.dataset == ds]
        for metric in LOWER_IS_BETTER:
            d = sub.dropna(subset=[metric])
            aov = pg.anova(data=d, dv=metric, between=["strategy", "alpha"], detailed=True)
            p = _p_col(aov)
            resid = d[metric] - d.groupby(["strategy", "alpha"])[metric].transform("mean")
            shapiro_p = stats.shapiro(resid).pvalue if resid.std() > 0 else np.nan
            levene_p = stats.levene(*[g[metric].values for _, g in d.groupby(["strategy", "alpha"])]).pvalue
            df_resid = int(aov.loc[aov.Source == "Residual", "DF"].iloc[0])
            for _, r in aov[aov.Source.isin(["strategy", "alpha", "strategy * alpha"])].iterrows():
                rows.append({"dataset": ds, "metric": metric, "effect": r.Source,
                             "df1": int(r.DF), "df2": df_resid, "F": r.F, "p": r[p], "np2": r.np2,
                             "shapiro_resid_p": shapiro_p, "levene_cells_p": levene_p})
    return pd.DataFrame(rows)


# ─── 3. Kruskal-Wallis per cell + pairwise Mann-Whitney (Holm) ─────────────

def kruskal_posthoc(df: pd.DataFrame, metrics) -> pd.DataFrame:
    rows = []
    for ds in DATASETS:
        for a in ALPHAS:
            sub = df[(df.dataset == ds) & (df.alpha == a)]
            for metric in metrics:
                groups = {s: sub[sub.strategy == s][metric].dropna().values for s in STRATEGIES}
                if any(len(v) < 2 for v in groups.values()):
                    rows.append({"dataset": ds, "alpha": a, "metric": metric,
                                 "note": "tidak dapat diuji (data kosong)"})
                    continue
                try:
                    h, p_kw = stats.kruskal(*groups.values())
                except ValueError:
                    h, p_kw = np.nan, np.nan
                pairs = list(combinations(STRATEGIES, 2))
                raw = [stats.mannwhitneyu(groups[x], groups[y], alternative="two-sided").pvalue
                       for x, y in pairs]
                adj = holm(raw)
                row = {"dataset": ds, "alpha": a, "metric": metric, "H": h, "p_kw": p_kw}
                for (x, y), pr, pa in zip(pairs, raw, adj):
                    key = f"{x[:4]}_vs_{y[:4]}"
                    row[f"p_{key}"] = pr
                    row[f"pholm_{key}"] = pa
                rows.append(row)
    return pd.DataFrame(rows)


# ─── 6. RM3: consistency across datasets ───────────────────────────────────

def three_way(df: pd.DataFrame, transform: str) -> pd.DataFrame:
    rows = []
    for metric in RM3_METRICS:
        d = df.dropna(subset=[metric]).copy()
        if transform == "zscore":
            d["y"] = d.groupby("dataset")[metric].transform(lambda s: (s - s.mean()) / s.std())
        else:
            d["y"] = d.groupby("dataset")[metric].rank()
        aov = pg.anova(data=d, dv="y", between=["strategy", "alpha", "dataset"], detailed=True)
        p = _p_col(aov)
        df_resid = int(aov.loc[aov.Source == "Residual", "DF"].iloc[0])
        for _, r in aov[aov.Source != "Residual"].iterrows():
            rows.append({"transform": transform, "metric": metric, "effect": r.Source,
                         "df1": int(r.DF), "df2": df_resid, "F": r.F, "p": r[p], "np2": r.np2})
    return pd.DataFrame(rows)


def ordering(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in RM3_METRICS:
        for a in ALPHAS:
            order = {}
            for ds in DATASETS:
                m = df[(df.dataset == ds) & (df.alpha == a)].groupby("strategy")[metric].mean()
                order[ds] = " > ".join(m.sort_values(ascending=LOWER_IS_BETTER[metric]).index)
            rows.append({"metric": metric, "alpha": a, "order_mnist": order["mnist"],
                         "order_cifar10": order["cifar10"],
                         "same": order["mnist"] == order["cifar10"]})
    return pd.DataFrame(rows)


def kendall(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in RM3_METRICS:
        cell = df.groupby(["dataset", "alpha", "strategy"])[metric].mean()
        mn = cell.loc["mnist"].sort_index()
        cf = cell.loc["cifar10"].sort_index()
        tau, p = stats.kendalltau(mn.values, cf.values)
        # Within-alpha agreement only: rank strategies inside each alpha,
        # which removes the shared alpha trend that inflates the 9-cell tau.
        within = []
        for a in ALPHAS:
            t, _ = stats.kendalltau(mn.loc[a].values, cf.loc[a].values)
            within.append(t)
        rows.append({"metric": metric, "kendall_tau_9cells": tau, "p": p,
                     "tau_within_alpha_mean": float(np.nanmean(within)),
                     "tau_within_a0.1": within[0], "tau_within_a0.5": within[1],
                     "tau_within_a1.0": within[2]})
    return pd.DataFrame(rows)


def accuracy_fairness_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Spearman A1-B1 over all runs of each dataset. A negative rho means
    higher accuracy goes with lower inequality, i.e. no trade-off.
    """
    rows = []
    for ds in DATASETS:
        g = df[df.dataset == ds]
        rho, p = stats.spearmanr(g["A1"], g["B1"])
        rows.append({"dataset": ds, "n": len(g), "spearman_rho_A1_B1": rho, "p": p})
    return pd.DataFrame(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load()
    print(f"Loaded {len(df)} runs (N={NUM_CLIENTS}), 18 cells x 5 seeds")

    outputs = {
        "extra_descriptive_ci.csv": descriptive(df),
        "extra_anova_two_way.csv": anova_two_way(df),
        "extra_kruskal_mannwhitney_holm.csv": kruskal_posthoc(df, list(LOWER_IS_BETTER)),
        "extra_time_to_target_mannwhitney_holm.csv": kruskal_posthoc(df, ["T"]),
        "extra_rm3_three_way_anova.csv": pd.concat([three_way(df, "zscore"), three_way(df, "rank")]),
        "extra_rm3_strategy_ordering.csv": ordering(df),
        "extra_rm3_kendall_tau.csv": kendall(df),
        "extra_rm2_spearman_A1_B1.csv": accuracy_fairness_correlation(df),
    }
    for name, table in outputs.items():
        table.to_csv(OUT_DIR / name, index=False)
        print(f"  saved {name} ({len(table)} rows)")


if __name__ == "__main__":
    main()
