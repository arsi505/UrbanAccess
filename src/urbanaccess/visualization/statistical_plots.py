"""F08 (city-level paired differences), F09 (forest plot), and F17 (Pareto diagnostics)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from urbanaccess.paths import ProjectPaths
from urbanaccess.visualization.data_sources import save_source_data
from urbanaccess.visualization.style import DOUBLE_COL_IN, PALETTE, save_figure_variants


def generate_f08_city_paired_differences(
    paths: ProjectPaths,
    figures_dir: Path,
) -> dict[str, Any]:
    """Generate sorted diverging horizontal bar chart across all 49 cities (F08)."""
    df = pd.read_parquet(
        paths.results_metrics / "d07_city_scenario_results.parquet",
        columns=[
            "city_id",
            "eval_group",
            "config_id",
            "method_id",
            "method_variant",
            "worst_coverage",
        ],
    )
    prim = df[df["config_id"] == "primary_30m_p35_len2_k2"]
    m01 = prim[prim["method_id"] == "M01_pamps_mean"].set_index("city_id")["worst_coverage"]
    b02 = prim[prim["method_id"] == "B02_support_ranking"].set_index("city_id")["worst_coverage"]
    paired = pd.DataFrame(
        {
            "city_id": m01.index,
            "m01_worst_coverage": m01.values,
            "b02_worst_coverage": b02.reindex(m01.index).values,
        }
    )
    paired["diff_pp"] = (paired["m01_worst_coverage"] - paired["b02_worst_coverage"]) * 100.0
    paired = paired.sort_values("diff_pp", ascending=True).reset_index(drop=True)

    sd_path, sd_hash = save_source_data(
        paired, figures_dir, "F08_city_paired_differences_m01_vs_b02.csv"
    )

    fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN, 6.9))
    y = np.arange(len(paired))
    colors = [PALETTE["vermilion"] if v < 0 else PALETTE["blue"] for v in paired["diff_pp"]]
    ax.barh(
        y,
        paired["diff_pp"],
        color=colors,
        edgecolor="#1A1A1A",
        linewidth=0.4,
        height=0.72,
    )
    ax.axvline(0.0, color="#1A1A1A", linewidth=0.9, linestyle="-")
    mean_pp = float(paired["diff_pp"].mean())
    ax.axvline(
        mean_pp,
        color=PALETTE["teal"],
        linewidth=1.0,
        linestyle="--",
        label=f"Mean = +{mean_pp:.2f} pp (44 positive, 5 negative)",
    )

    ax.set_yticks(y)
    ax.set_yticklabels(
        [c.replace("-", " ").title() for c in paired["city_id"]],
        fontsize=6.2,
    )
    ax.set_xlabel("Worst-Case Coverage Difference: PAMPS-Mean minus B02 Support (pp)")
    ax.set_title("City-Level Paired Differences Across All 49 Eligible Urban Areas (30 min, P35)")

    # Explicitly annotate the 5 negative cities so even small negative Buffalo is visible
    for idx, r in paired[paired["diff_pp"] < 0].iterrows():
        ax.text(
            r["diff_pp"] - 0.35,
            idx,
            f"{r['diff_pp']:.4f} pp" if abs(r["diff_pp"]) < 0.05 else f"{r['diff_pp']:.2f} pp",
            ha="right",
            va="center",
            fontsize=5.8,
            color=PALETTE["vermilion"],
            fontweight="bold",
        )

    ax.set_xlim(min(paired["diff_pp"].min() - 4.8, -6.5), paired["diff_pp"].max() + 2.2)
    ax.legend(loc="lower right", fontsize=7.0)
    fig.tight_layout()
    meta = save_figure_variants(fig, figures_dir, "F08_city_paired_differences")
    return {
        "fig_id": "F08",
        "outputs": meta,
        "source_data_path": str(sd_path),
        "source_data_hash": sd_hash,
    }


def generate_f09_effect_sizes_forest(
    paths: ProjectPaths,
    figures_dir: Path,
) -> dict[str, Any]:
    """Generate forest plot of group-level paired effects & conditional bootstrap CIs (F09)."""
    ui = pd.read_csv(paths.results_statistics / "d08_uncertainty_intervals.csv")
    grp = ui[ui["unit"] == "group_block_bootstrap"].copy()
    grp["mean_diff_pp"] = grp["observed_mean_diff"] * 100.0
    grp["ci_lower_pp"] = grp["ci_lower"] * 100.0
    grp["ci_upper_pp"] = grp["ci_upper"] * 100.0

    # Keep informative contrasts in clean order
    desired = [
        ("M01_vs_B02", "worst_coverage", "M01 vs B02/B03/B04 (Worst Cov.)"),
        ("M01_vs_B01_exact_expectation", "worst_coverage", "M01 vs B01 Exact Exp. (Worst Cov.)"),
        ("M01_vs_B02", "mean_coverage", "M01 vs B02/B03/B04 (Mean Cov.)"),
        ("M01_vs_B01_exact_expectation", "mean_coverage", "M01 vs B01 Exact Exp. (Mean Cov.)"),
        ("M01_vs_B05", "worst_coverage", "M01 vs B05 Unweighted (Worst Cov.)"),
        ("M02_vs_M01", "worst_coverage", "M02 vs M01 (Worst Cov.)"),
        ("M01_vs_B02", "mean_pairwise_redundancy", "M01 vs B02/B03/B04 (Redundancy)"),
    ]
    rows = []
    for comp, met, lbl in desired:
        sub = grp[(grp["comparison"] == comp) & (grp["metric"] == met)].iloc[0]
        rows.append(
            {
                "label": lbl,
                "comparison": comp,
                "metric": met,
                "n_blocks": int(sub["n_blocks"]),
                "n_resamples": int(sub["n_resamples"]),
                "mean_diff_pp": float(sub["mean_diff_pp"]),
                "ci_lower_pp": float(sub["ci_lower_pp"]),
                "ci_upper_pp": float(sub["ci_upper_pp"]),
            }
        )
    plot_df = pd.DataFrame(rows)
    sd_path, sd_hash = save_source_data(plot_df, figures_dir, "F09_group_effect_sizes_forest.csv")

    fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN, 3.25))
    y = np.arange(len(plot_df))[::-1]
    ax.axvline(0.0, color="#1A1A1A", linestyle="--", linewidth=0.9)

    for idx, (_, r) in enumerate(plot_df.iterrows()):
        yi = y[idx]
        if r["metric"] == "mean_pairwise_redundancy":
            c = PALETTE["teal"]
        elif abs(r["mean_diff_pp"]) < 1e-12:
            c = PALETTE["grey"]
        else:
            c = PALETTE["blue"]
        err_low = r["mean_diff_pp"] - r["ci_lower_pp"]
        err_high = r["ci_upper_pp"] - r["mean_diff_pp"]
        ax.errorbar(
            r["mean_diff_pp"],
            yi,
            xerr=[[err_low], [err_high]],
            fmt="o",
            color=c,
            ecolor=c,
            elinewidth=1.4,
            capsize=3.5,
            markersize=5.0,
        )
        ax.text(
            7.2,
            yi,
            f"{r['mean_diff_pp']:+.2f} [{r['ci_lower_pp']:+.2f}, {r['ci_upper_pp']:+.2f}]",
            va="center",
            ha="left",
            fontsize=6.5,
            color="#1A1A1A",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["label"], fontsize=7.0)
    ax.set_xlabel(
        "Paired Difference (percentage points; conditional 95% group-block bootstrap CI, N=47)"
    )
    ax.set_xlim(-12.5, 13.8)
    ax.set_title(
        "Geographical-Group Paired Effects (Conditional on Saved 47-Fold CV; 10,000 Resamples)"
    )
    fig.tight_layout()
    meta = save_figure_variants(fig, figures_dir, "F09_effect_sizes_forest")
    return {
        "fig_id": "F09",
        "outputs": meta,
        "source_data_path": str(sd_path),
        "source_data_hash": sd_hash,
    }


def generate_f17_pareto_diagnostics(
    paths: ProjectPaths,
    figures_dir: Path,
) -> dict[str, Any]:
    """Generate training-set coverage trade-offs and Pareto diagnostics from D05 (F17)."""
    diag = pd.read_csv(paths.results_metrics / "d05_combination_diagnostics.csv")
    sd_path, sd_hash = save_source_data(diag, figures_dir, "F17_training_pareto_diagnostics.csv")

    fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN, 3.2))
    dom = diag[~diag["is_nondominated"]]
    nondom = diag[diag["is_nondominated"] & ~diag["is_selected_m01"]]
    opt = diag[diag["is_selected_m01"]]

    ax.scatter(
        dom["mean_coverage"] * 100.0,
        dom["worst_case_coverage"] * 100.0,
        s=38,
        color=PALETTE["grey"],
        alpha=0.75,
        edgecolors="#1A1A1A",
        linewidths=0.5,
        label=f"Dominated combinations ({len(dom)})",
        zorder=2,
    )
    ax.scatter(
        nondom["mean_coverage"] * 100.0,
        nondom["worst_case_coverage"] * 100.0,
        s=55,
        color=PALETTE["amber"],
        marker="D",
        edgecolors="#1A1A1A",
        linewidths=0.6,
        label=f"Other Pareto-nondominated ({len(nondom)})",
        zorder=3,
    )
    ax.scatter(
        opt["mean_coverage"] * 100.0,
        opt["worst_case_coverage"] * 100.0,
        s=95,
        color=PALETTE["blue"],
        marker="*",
        edgecolors="#1A1A1A",
        linewidths=0.7,
        label="Shared M01 & M02 optimum (Grocery+Edu ; Health+Social)",
        zorder=5,
    )

    for _, r in opt.iterrows():
        ax.annotate(
            f"Shared Optimum\n(Mean={r['mean_coverage'] * 100:.2f}%, "
            f"Worst={r['worst_case_coverage'] * 100:.2f}%)",
            xy=(r["mean_coverage"] * 100.0, r["worst_case_coverage"] * 100.0),
            xytext=(-78, -28),
            textcoords="offset points",
            fontsize=6.5,
            fontweight="bold",
            color=PALETTE["navy"],
            arrowprops={"arrowstyle": "->", "color": PALETTE["navy"], "lw": 0.8},
        )

    ax.set_xlabel("Training-Set Mean-Scenario Population Coverage (%)")
    ax.set_ylabel("Training-Set Worst-Case Population Coverage (%)")
    ax.set_title(
        "Training-Set Optimization Diagnostics: All C(6,2)=15 Combinations (Historical Dev)"
    )
    ax.legend(loc="lower right", fontsize=6.6)
    fig.tight_layout()
    meta = save_figure_variants(fig, figures_dir, "F17_pareto_diagnostics")
    return {
        "fig_id": "F17",
        "outputs": meta,
        "source_data_path": str(sd_path),
        "source_data_hash": sd_hash,
    }
