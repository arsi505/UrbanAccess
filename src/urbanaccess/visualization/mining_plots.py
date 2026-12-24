"""F04 (pattern support heatmap) and F05 (mining performance) visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from urbanaccess.paths import ProjectPaths
from urbanaccess.visualization.data_sources import load_all_city_pattern_support, save_source_data
from urbanaccess.visualization.style import DOUBLE_COL_IN, PALETTE, save_figure_variants


def generate_f04_pattern_support_heatmap(
    paths: ProjectPaths,
    figures_dir: Path,
) -> dict[str, Any]:
    """Generate heatmap of ordinary & weighted support for 6 pairs x 3 scenarios (F04)."""
    df = load_all_city_pattern_support(paths)
    sd_path, sd_hash = save_source_data(df, figures_dir, "F04_all_city_pair_support_heatmap.csv")

    scenarios = ["walking_30m_p35", "cycling_30m_p35", "driving_30m_p35"]
    scen_labels = ["Walking 30m", "Cycling 30m", "Driving 30m"]
    patterns = [
        "healthcare + social_support",
        "education + social_support",
        "grocery + social_support",
        "grocery + education",
        "grocery + healthcare",
        "healthcare + education",
    ]
    pat_labels = [
        "Healthcare + Social*",
        "Education + Social",
        "Grocery + Social",
        "Grocery + Education*",
        "Grocery + Healthcare",
        "Healthcare + Education",
    ]

    mat_ord = np.zeros((len(patterns), len(scenarios)))
    mat_wt = np.zeros((len(patterns), len(scenarios)))
    for i, pat in enumerate(patterns):
        for j, scen in enumerate(scenarios):
            row = df[(df["pattern"] == pat) & (df["scenario_id"] == scen)].iloc[0]
            mat_ord[i, j] = row["ordinary_support"] * 100.0
            mat_wt[i, j] = row["weighted_support"] * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL_IN, 3.1), sharey=True)
    vmin = min(mat_ord.min(), mat_wt.min())
    vmax = max(mat_ord.max(), mat_wt.max())

    for ax, mat, title in [
        (ax1, mat_ord, "A. Ordinary Transaction Support (%)"),
        (ax2, mat_wt, "B. Population-Weighted Support (%)"),
    ]:
        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(scenarios)))
        ax.set_xticklabels(scen_labels, fontsize=7.0)
        ax.set_yticks(np.arange(len(patterns)))
        ax.set_yticklabels(pat_labels, fontsize=7.0)
        ax.set_title(title)
        ax.grid(False)
        for i in range(len(patterns)):
            for j in range(len(scenarios)):
                val = mat[i, j]
                txt_color = "white" if val > (vmin + vmax) * 0.58 else "#1A1A1A"
                ax.text(
                    j,
                    i,
                    f"{val:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=6.8,
                    fontweight="bold"
                    if patterns[i]
                    in {
                        "grocery + education",
                        "healthcare + social_support",
                    }
                    else "normal",
                    color=txt_color,
                )

    cbar = fig.colorbar(im, ax=[ax1, ax2], fraction=0.028, pad=0.03)
    cbar.set_label("Support (% of tracts / pop.; all >= 5% min_support)", fontsize=6.8)
    fig.suptitle(
        "Descriptive All-City Two-Item Support (37,360 Tracts; * = Primary PAMPS Selected)",
        fontsize=8.6,
        fontweight="bold",
        y=1.02,
    )
    meta = save_figure_variants(fig, figures_dir, "F04_pattern_support_heatmap")
    return {
        "fig_id": "F04",
        "outputs": meta,
        "source_data_path": str(sd_path),
        "source_data_hash": sd_hash,
    }


def generate_f05_mining_performance(
    paths: ProjectPaths,
    figures_dir: Path,
) -> dict[str, Any]:
    """Generate mining runtime and traced memory comparison from D07 E02 (F05)."""
    perf = pd.read_csv(paths.results_metrics / "d07_e02_mining_performance.csv")
    sd_path, sd_hash = save_source_data(perf, figures_dir, "F05_mining_algorithm_performance.csv")

    algos = ["apriori", "fp_growth", "exhaustive"]
    algo_labels = {"apriori": "Apriori", "fp_growth": "FP-Growth", "exhaustive": "Exhaustive"}
    algo_colors = {
        "apriori": PALETTE["amber"],
        "fp_growth": PALETTE["blue"],
        "exhaustive": PALETTE["grey"],
    }

    real_df = perf[perf["dataset_type"].str.startswith("real")].copy()
    syn_df = perf[perf["dataset_type"].str.startswith("synthetic")].copy()

    fig, (ax_real, ax_syn, ax_mem) = plt.subplots(1, 3, figsize=(DOUBLE_COL_IN, 2.95))

    # Panel A: Real data (V=4)
    real_labels = real_df["dataset_label"].unique().tolist()
    x_r = np.arange(len(real_labels))
    w = 0.25
    for idx, alg in enumerate(algos):
        sub = real_df[real_df["algorithm"] == alg].set_index("dataset_label").reindex(real_labels)
        y = sub["median_runtime_ms"].to_numpy()
        yerr = [y - sub["min_runtime_ms"].to_numpy(), sub["max_runtime_ms"].to_numpy() - y]
        ax_real.bar(
            x_r + (idx - 1) * w,
            y,
            width=w,
            color=algo_colors[alg],
            edgecolor="#1A1A1A",
            linewidth=0.5,
            label=algo_labels[alg],
            yerr=yerr,
            capsize=2,
            error_kw={"lw": 0.6},
        )
    ax_real.set_xticks(x_r)
    ax_real.set_xticklabels(
        [lbl.replace("_30m_p35", "").title() for lbl in real_labels],
        fontsize=6.8,
    )
    ax_real.set_ylabel("Median Runtime (ms)")
    ax_real.set_title("A. Real Data (V=4, N=37,360)")
    ax_real.legend(loc="upper right", fontsize=6.0)

    # Panel B: Synthetic scalability
    syn_labels = syn_df["dataset_label"].unique().tolist()
    x_s = np.arange(len(syn_labels))
    for alg in algos:
        sub = syn_df[syn_df["algorithm"] == alg].set_index("dataset_label").reindex(syn_labels)
        ax_syn.plot(
            x_s,
            sub["median_runtime_ms"],
            marker="o",
            markersize=4.0,
            color=algo_colors[alg],
            linewidth=1.3,
            label=algo_labels[alg],
        )
    ax_syn.set_yscale("log")
    ax_syn.set_xticks(x_s)
    ax_syn.set_xticklabels(
        [lbl.replace("syn_", "").replace("_", "\n") for lbl in syn_labels],
        fontsize=6.3,
    )
    ax_syn.set_ylabel("Median Runtime (ms, log scale)")
    ax_syn.set_title("B. Synthetic Scalability")

    # Panel C: Traced Python allocations (KB)
    for alg in algos:
        sub = syn_df[syn_df["algorithm"] == alg].set_index("dataset_label").reindex(syn_labels)
        ax_mem.plot(
            x_s,
            sub["peak_traced_python_alloc_kb"],
            marker="s",
            markersize=3.8,
            linestyle="--",
            color=algo_colors[alg],
            linewidth=1.2,
            label=algo_labels[alg],
        )
    ax_mem.set_xticks(x_s)
    ax_mem.set_xticklabels(
        [lbl.replace("syn_", "").replace("_", "\n") for lbl in syn_labels],
        fontsize=6.3,
    )
    ax_mem.set_ylabel("Peak Traced Python Alloc. (KB)")
    ax_mem.set_title("C. Traced Python Memory")

    fig.tight_layout(w_pad=1.1)
    meta = save_figure_variants(fig, figures_dir, "F05_mining_performance")
    return {
        "fig_id": "F05",
        "outputs": meta,
        "source_data_path": str(sd_path),
        "source_data_hash": sd_hash,
    }
