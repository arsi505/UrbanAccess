"""F14: Matched ablation studies visualization (E09)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from urbanaccess.paths import ProjectPaths
from urbanaccess.visualization.data_sources import save_source_data
from urbanaccess.visualization.style import DOUBLE_COL_IN, PALETTE, save_figure_variants


def generate_f14_matched_ablations(
    paths: ProjectPaths,
    figures_dir: Path,
) -> dict[str, Any]:
    """Generate matched ablation decomposition chart across Ablations A-G (F14)."""
    abl = pd.read_csv(paths.results_statistics / "d08_ablation_analysis.csv")
    sd_path, sd_hash = save_source_data(abl, figures_dir, "F14_matched_ablation_decomposition.csv")

    order = [
        ("A_pop_weight_in_ranking", "A. Pop. Weight in Ranking\n(B03 vs B02)"),
        ("B_collective_coverage_single_scenario", "B. Union Cov. 1-Scenario\n(B04 vs B03)"),
        ("C_collective_multiscenario_selection", "C. Union Cov. Multi-Scenario\n(M01 vs B03-Mean)"),
        ("D_pop_weight_in_mean_optimization", "D. Pop. Weight in Mean Opt.\n(M01 vs B05)"),
        ("E_pop_weight_in_worst_optimization", "E. Pop. Weight in Worst Opt.\n(M02 vs B05-Worst)"),
        ("F_multiscenario_vs_single_scenario", "F. Multi vs 1-Scenario Opt.\n(M01 vs B04)"),
        ("G_mean_vs_worst_objective", "G. Worst vs Mean Objective\n(M02 vs M01)"),
    ]

    fig, (ax_w, ax_r) = plt.subplots(1, 2, figsize=(DOUBLE_COL_IN, 3.3), sharey=True)
    y = np.arange(len(order))[::-1]

    for ax, metric, title, color_pos in [
        (ax_w, "worst_coverage", "A. Worst-Case Coverage Delta (pp)", PALETTE["blue"]),
        (ax_r, "mean_pairwise_redundancy", "B. Pairwise Redundancy Delta (pp)", PALETTE["teal"]),
    ]:
        sub = abl[abl["metric"] == metric].set_index("ablation_id")
        vals = [float(sub.loc[aid, "mean_diff_pp"]) for aid, _ in order]
        bars = ax.barh(
            y,
            vals,
            color=[PALETTE["grey"] if abs(v) < 1e-12 else color_pos for v in vals],
            edgecolor="#1A1A1A",
            linewidth=0.55,
            height=0.62,
        )
        ax.axvline(0.0, color="#1A1A1A", linewidth=0.85)
        for yi, v in zip(y, vals):
            offset = 0.35 if v >= 0 else -0.35
            ha = "left" if v >= 0 else "right"
            ax.text(
                v + offset,
                yi,
                f"{v:+.2f} pp" if abs(v) >= 1e-12 else "0.00 pp (49/49 ties)",
                va="center",
                ha=ha,
                fontsize=6.2,
                fontweight="bold" if abs(v) >= 1e-12 else "normal",
            )
        ax.set_title(title, fontsize=8.0)
        ax.set_xlabel("Paired Difference (percentage points, N=49 cities)")
        _ = bars

    ax_w.set_xlim(-0.8, 9.2)
    ax_r.set_xlim(-16.5, 5.5)
    ax_w.set_yticks(y)
    ax_w.set_yticklabels([lbl for _, lbl in order], fontsize=6.5)

    fig.suptitle(
        "Matched Ablation Studies (E09): Isolating Collective Multi-Scenario Union Optimization",
        fontsize=8.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout(w_pad=1.0)
    meta = save_figure_variants(fig, figures_dir, "F14_matched_ablations")
    return {
        "fig_id": "F14",
        "outputs": meta,
        "source_data_path": str(sd_path),
        "source_data_hash": sd_hash,
    }
