"""F06, F07, and F16 benchmark comparison and pattern selection visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from urbanaccess.paths import ProjectPaths
from urbanaccess.visualization.data_sources import save_source_data
from urbanaccess.visualization.style import (
    DOUBLE_COL_IN,
    METHOD_COLORS,
    METHOD_HATCHES,
    METHOD_LABELS,
    METHOD_ORDER,
    PALETTE,
    save_figure_variants,
)


def generate_f06_primary_benchmark(
    paths: ProjectPaths,
    figures_dir: Path,
) -> dict[str, Any]:
    """Generate primary 7-method benchmark comparison (city-macro & group-macro) (F06)."""
    stats_dir = paths.results_statistics
    city_df = pd.read_csv(stats_dir / "d08_primary_summary.csv")
    city_worst = city_df[city_df["metric"] == "worst_coverage"].copy()
    city_worst["estimand"] = "City-Macro (N=49)"

    grp_df = pd.read_csv(stats_dir / "d08_group_descriptive.csv")
    grp_worst = grp_df[grp_df["metric"] == "worst_coverage"].copy()
    grp_worst["estimand"] = "Geo-Group-Macro (N=47)"

    rand_exp = pd.read_csv(paths.results_metrics / "d07_random_expectation.csv")
    b01_exact_group_mean = float(rand_exp["macro_worst_mean"].mean())

    combined = pd.concat(
        [
            city_worst[["method_id", "estimand", "mean", "median", "std", "q1", "q3"]],
            grp_worst[["method_id", "estimand", "mean", "median", "std", "q1", "q3"]],
            pd.DataFrame(
                [
                    {
                        "method_id": "B01_exact_expectation",
                        "estimand": "Geo-Group-Macro (N=47)",
                        "mean": b01_exact_group_mean,
                        "median": float(rand_exp["macro_worst_mean"].median()),
                        "std": float(rand_exp["macro_worst_mean"].std(ddof=1)),
                        "q1": float(rand_exp["macro_worst_mean"].quantile(0.25)),
                        "q3": float(rand_exp["macro_worst_mean"].quantile(0.75)),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    sd_path, sd_hash = save_source_data(
        combined, figures_dir, "F06_primary_seven_method_benchmark.csv"
    )

    fig, (ax_c, ax_g) = plt.subplots(1, 2, figsize=(DOUBLE_COL_IN, 3.2), sharey=True)

    # Panel A: City-macro (N=49)
    c_vals = [float(city_worst[city_worst["method_id"] == m]["mean"].iloc[0]) for m in METHOD_ORDER]
    x = np.arange(len(METHOD_ORDER))
    bars_c = ax_c.bar(
        x,
        c_vals,
        color=[METHOD_COLORS[m] for m in METHOD_ORDER],
        edgecolor="#1A1A1A",
        linewidth=0.6,
        width=0.66,
    )
    for b, m in zip(bars_c, METHOD_ORDER):
        if METHOD_HATCHES[m]:
            b.set_hatch(METHOD_HATCHES[m])
        ax_c.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.008,
            f"{b.get_height():.4f}",
            ha="center",
            va="bottom",
            fontsize=6.0,
            rotation=0,
        )
    short_labels = {
        "B01_random": "B01\nRandom",
        "B01_exact_expectation": "B01\nExact Exp.",
        "B02_support_ranking": "B02\nSupport",
        "B03_weighted_support_ranking": "B03\nWt. Sup.",
        "B04_single_scenario_exact": "B04\n1-Scen.",
        "B05_unweighted_multiscenario_exact": "B05\nUnwt. M.",
        "M01_pamps_mean": "M01\nPAMPS-M",
        "M02_pamps_worst": "M02\nPAMPS-W",
    }
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(
        [short_labels[m] for m in METHOD_ORDER],
        fontsize=6.1,
    )
    ax_c.set_ylabel("Worst-Case Population Coverage")
    ax_c.set_title("A. City-Macro Average (N = 49 Cities)")
    ax_c.set_ylim(0, 0.46)

    # Panel B: Geo-group-macro (N=47) with B01 exact expectation
    grp_order = ["B01_exact_expectation"] + METHOD_ORDER[1:]
    g_vals = [
        b01_exact_group_mean
        if m == "B01_exact_expectation"
        else float(grp_worst[grp_worst["method_id"] == m]["mean"].iloc[0])
        for m in grp_order
    ]
    bars_g = ax_g.bar(
        x,
        g_vals,
        color=[METHOD_COLORS[m] for m in grp_order],
        edgecolor="#1A1A1A",
        linewidth=0.6,
        width=0.66,
    )
    for b, m in zip(bars_g, grp_order):
        if METHOD_HATCHES[m]:
            b.set_hatch(METHOD_HATCHES[m])
        ax_g.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.008,
            f"{b.get_height():.4f}",
            ha="center",
            va="bottom",
            fontsize=6.0,
        )
    ax_g.set_xticks(x)
    ax_g.set_xticklabels(
        [short_labels[m] for m in grp_order],
        fontsize=6.1,
    )
    ax_g.set_title("B. Geo-Group-Macro Average (N = 47 Groups)")

    fig.suptitle(
        "Primary Benchmark Comparison (30 min, P35, len=2, k=2)",
        fontsize=9.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout(w_pad=1.0)
    meta = save_figure_variants(fig, figures_dir, "F06_primary_benchmark")
    return {
        "fig_id": "F06",
        "outputs": meta,
        "source_data_path": str(sd_path),
        "source_data_hash": sd_hash,
    }


def generate_f07_coverage_and_redundancy(
    paths: ProjectPaths,
    figures_dir: Path,
) -> dict[str, Any]:
    """Generate 3-panel coverage & pairwise redundancy comparison (F07)."""
    summary = pd.read_csv(paths.results_statistics / "d08_primary_summary.csv")
    sd_path, sd_hash = save_source_data(summary, figures_dir, "F07_coverage_and_redundancy.csv")

    panels = [
        ("worst_coverage", "A. Worst-Case Coverage (Higher Better)", (0.0, 0.48)),
        ("mean_coverage", "B. Mean-Scenario Coverage (Higher Better)", (0.0, 0.56)),
        ("mean_pairwise_redundancy", "C. Pairwise Redundancy (Lower Better)", (0.0, 0.86)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL_IN, 3.05))
    x = np.arange(len(METHOD_ORDER))
    for ax, (metric, title, ylim) in zip(axes, panels):
        sub = summary[summary["metric"] == metric].set_index("method_id").reindex(METHOD_ORDER)
        vals = sub["mean"].to_numpy()
        stds = sub["std"].to_numpy()
        bars = ax.bar(
            x,
            vals,
            yerr=stds,
            capsize=2,
            error_kw={"lw": 0.6, "ecolor": "#333333"},
            color=[METHOD_COLORS[m] for m in METHOD_ORDER],
            edgecolor="#1A1A1A",
            linewidth=0.55,
            width=0.66,
        )
        for b, m in zip(bars, METHOD_ORDER):
            if METHOD_HATCHES[m]:
                b.set_hatch(METHOD_HATCHES[m])
        ax.set_xticks(x)
        ax.set_xticklabels(
            [m.split("_")[0] for m in METHOD_ORDER],
            fontsize=6.8,
        )
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=7.6)
        ax.set_ylabel("Proportion (City Mean ± SD, N=49)")

    fig.tight_layout(w_pad=0.9)
    meta = save_figure_variants(fig, figures_dir, "F07_coverage_and_redundancy")
    return {
        "fig_id": "F07",
        "outputs": meta,
        "source_data_path": str(sd_path),
        "source_data_hash": sd_hash,
    }


def generate_f16_representative_patterns(
    paths: ProjectPaths,
    figures_dir: Path,
) -> dict[str, Any]:
    """Generate representative pattern selection frequency chart across 47 folds (F16)."""
    freq = pd.read_csv(paths.results_metrics / "d07_pattern_selection_frequency.csv")
    sd_path, sd_hash = save_source_data(
        freq, figures_dir, "F16_representative_pattern_frequencies.csv"
    )

    methods = [
        "B02_support_ranking",
        "B03_weighted_support_ranking",
        "B04_single_scenario_exact",
        "B05_unweighted_multiscenario_exact",
        "M01_pamps_mean",
        "M02_pamps_worst",
    ]
    sub = freq[freq["method_id"].isin(methods)].copy()
    patterns = sorted(sub["selected_patterns"].unique().tolist())

    fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN, 2.7))
    x = np.arange(len(methods))
    bottom = np.zeros(len(methods))
    pat_colors = [PALETTE["amber"], PALETTE["blue"], PALETTE["teal"], PALETTE["purple"]]

    for idx, pat in enumerate(patterns):
        counts = []
        for m in methods:
            row = sub[(sub["method_id"] == m) & (sub["selected_patterns"] == pat)]
            counts.append(int(row["fold_count"].iloc[0]) if not row.empty else 0)
        ax.bar(
            x,
            counts,
            bottom=bottom,
            label=pat.replace("_", " ").title(),
            color=pat_colors[idx % len(pat_colors)],
            edgecolor="#1A1A1A",
            linewidth=0.55,
            width=0.58,
        )
        for j, c in enumerate(counts):
            if c > 0:
                ax.text(
                    j,
                    bottom[j] + c / 2,
                    f"{c}/47",
                    ha="center",
                    va="center",
                    fontsize=6.8,
                    fontweight="bold",
                    color="white" if idx == 1 else "#1A1A1A",
                )
        bottom += np.array(counts)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [METHOD_LABELS[m].replace(" ", "\n", 1) for m in methods],
        fontsize=6.8,
    )
    ax.set_ylabel("Folds Selected (of 47)")
    ax.set_ylim(0, 54)
    ax.set_title("Selected Pattern-Pair Stability Across 47 Grouped-CV Training Folds")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=6.6)
    fig.tight_layout()
    meta = save_figure_variants(fig, figures_dir, "F16_representative_patterns")
    return {
        "fig_id": "F16",
        "outputs": meta,
        "source_data_path": str(sd_path),
        "source_data_hash": sd_hash,
    }
