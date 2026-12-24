"""F02 (geographical distribution) and F03 (deficiency distributions) visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from urbanaccess.paths import ProjectPaths
from urbanaccess.visualization.data_sources import load_city_coordinates, save_source_data
from urbanaccess.visualization.style import DOUBLE_COL_IN, PALETTE, save_figure_variants


def generate_f02_geographical_distribution(
    paths: ProjectPaths,
    figures_dir: Path,
) -> dict[str, Any]:
    """Generate geographical distribution map of all 50 US urban areas (F02)."""
    city_df = load_city_coordinates(paths)
    sd_path, sd_hash = save_source_data(
        city_df, figures_dir, "F02_city_geographical_distribution.csv"
    )

    fig, (ax_map, ax_bar) = plt.subplots(
        1,
        2,
        figsize=(DOUBLE_COL_IN, 3.3),
        gridspec_kw={"width_ratios": [1.55, 1.0]},
    )

    cat_styles = {
        "Eligible (Single-City Group, 40)": {
            "color": PALETTE["blue"],
            "marker": "o",
            "size_scale": 1.0,
            "zorder": 3,
        },
        "Eligible (Historical Dev, 5)": {
            "color": PALETTE["teal"],
            "marker": "s",
            "size_scale": 1.15,
            "zorder": 4,
        },
        "Eligible (Multi-City Group, 4)": {
            "color": PALETTE["amber"],
            "marker": "^",
            "size_scale": 1.2,
            "zorder": 5,
        },
        "Excluded (Louisville)": {
            "color": PALETTE["vermilion"],
            "marker": "X",
            "size_scale": 1.35,
            "zorder": 6,
        },
    }

    # Draw connecting lines for the 2 geographically overlapping groups
    for grp_id in city_df.groupby("geo_group_id")["city_id"].nunique().loc[lambda s: s > 1].index:
        sub = city_df[city_df["geo_group_id"] == grp_id]
        if len(sub) == 2:
            ax_map.plot(
                sub["lon"],
                sub["lat"],
                color=PALETTE["vermilion"],
                linestyle="--",
                linewidth=1.0,
                zorder=2,
            )

    for cat, st in cat_styles.items():
        sub = city_df[city_df["city_category"] == cat]
        sizes = np.clip(sub["n_tracts"].to_numpy(dtype=float) / 15.0, 22, 180) * st["size_scale"]
        ax_map.scatter(
            sub["lon"],
            sub["lat"],
            s=sizes,
            c=st["color"],
            marker=st["marker"],
            alpha=0.88,
            edgecolors="#1A1A1A",
            linewidths=0.6,
            label=cat,
            zorder=st["zorder"],
        )

    # Annotate key reference cities cleanly
    key_labels = {
        "seattle": (1.0, -7.0),
        "austin": (-2.0, -8.5),
        "chicago": (-3.0, 6.0),
        "boston": (1.5, 4.5),
        "miami": (-11.0, -4.0),
        "louisville": (-10.0, -7.0),
        "phoenix": (-10.0, -6.5),
        "tucson": (2.0, -6.0),
        "bridgeport": (2.0, -5.0),
        "new-york": (-12.0, 4.0),
    }
    for cid, (dx, dy) in key_labels.items():
        row = city_df[city_df["city_id"] == cid]
        if not row.empty:
            r = row.iloc[0]
            ax_map.annotate(
                cid.replace("-", " ").title(),
                xy=(r["lon"], r["lat"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=5.8,
                color="#1A1A1A",
                arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.45},
            )

    ax_map.set_xlim(-126, -66)
    ax_map.set_ylim(23, 50)
    ax_map.set_xlabel("Longitude (degrees, tract centroid mean)")
    ax_map.set_ylabel("Latitude (degrees, tract centroid mean)")
    ax_map.set_title("A. Spatial Distribution of 50 Audited Urban Areas")
    ax_map.legend(loc="lower left", fontsize=6.0, frameon=True, handletextpad=0.3)

    # Panel B: Top 15 cities by tract count + Louisville highlighted
    top_df = (
        pd.concat(
            [
                city_df.sort_values("n_tracts", ascending=False).head(12),
                city_df[city_df["city_id"] == "louisville"],
            ]
        )
        .drop_duplicates("city_id")
        .sort_values("n_tracts", ascending=True)
    )

    bar_colors = [cat_styles[c]["color"] for c in top_df["city_category"]]
    y_pos = np.arange(len(top_df))
    ax_bar.barh(
        y_pos,
        top_df["n_tracts"],
        color=bar_colors,
        edgecolor="#1A1A1A",
        linewidth=0.5,
        height=0.72,
    )
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(
        [c.replace("-", " ").title() for c in top_df["city_id"]],
        fontsize=6.3,
    )
    ax_bar.set_xlabel("Verified Census Tract Count")
    ax_bar.set_title("B. Largest Urban Areas & Excluded City")
    for idx, (_, r) in enumerate(top_df.iterrows()):
        ax_bar.text(
            r["n_tracts"] + 45,
            idx,
            f"{int(r['n_tracts']):,}",
            va="center",
            fontsize=5.8,
        )
    ax_bar.set_xlim(0, top_df["n_tracts"].max() * 1.18)

    fig.tight_layout(w_pad=1.4)
    meta = save_figure_variants(fig, figures_dir, "F02_geographical_distribution")
    return {
        "fig_id": "F02",
        "outputs": meta,
        "source_data_path": str(sd_path),
        "source_data_hash": sd_hash,
    }


def generate_f03_deficiency_distributions(
    paths: ProjectPaths,
    figures_dir: Path,
) -> dict[str, Any]:
    """Generate realized city-level deficiency proportions across categories & modes (F03)."""
    rates = pd.read_csv(paths.results_audits / "d02_deficiency_rates.csv")
    primary_scenarios = ["walking_30m_p35", "cycling_30m_p35", "driving_30m_p35"]
    sub = rates[rates["scenario_id"].isin(primary_scenarios)].copy()
    sub["mode"] = sub["scenario_id"].str.split("_").str[0].str.title()
    sub["category_label"] = sub["category"].str.replace("_", " ").str.title()

    sd_path, sd_hash = save_source_data(
        sub, figures_dir, "F03_realized_deficiency_distributions.csv"
    )

    categories = ["Grocery", "Healthcare", "Education", "Social Support"]
    modes = ["Walking", "Cycling", "Driving"]
    mode_colors = {
        "Walking": PALETTE["blue"],
        "Cycling": PALETTE["teal"],
        "Driving": PALETTE["amber"],
    }

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL_IN, 3.0), sharey=True)
    for ax, mode in zip(axes, modes):
        m_df = sub[sub["mode"] == mode]
        data_arrays = [
            m_df[m_df["category_label"] == cat]["realized_deficiency_pct"].to_numpy()
            for cat in categories
        ]
        bp = ax.boxplot(
            data_arrays,
            positions=np.arange(len(categories)),
            widths=0.52,
            patch_artist=True,
            showfliers=True,
            flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.5, "color": "#555555"},
            medianprops={"color": "#111111", "linewidth": 1.2},
            whiskerprops={"color": "#444444", "linewidth": 0.7},
            capprops={"color": "#444444", "linewidth": 0.7},
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(mode_colors[mode])
            patch.set_alpha(0.72)
            patch.set_edgecolor("#1A1A1A")
            patch.set_linewidth(0.7)

        ax.axhline(
            35.0,
            color=PALETTE["vermilion"],
            linestyle="--",
            linewidth=1.0,
            label="Nominal 35% target" if mode == "Walking" else None,
        )
        ax.set_xticks(np.arange(len(categories)))
        ax.set_xticklabels(["Groc.", "Health.", "Edu.", "Social"], fontsize=7.0)
        ax.set_title(f"{mode} (30 min, P35)")
        ax.set_ylim(0, 105)

    axes[0].set_ylabel("Realized Deficiency Proportion (%)")
    axes[0].legend(loc="upper left", fontsize=6.5)
    fig.suptitle(
        "City-Level Realized Relative Deficiency Proportions Across 49 Eligible Cities",
        fontsize=9.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    meta = save_figure_variants(fig, figures_dir, "F03_deficiency_distributions")
    return {
        "fig_id": "F03",
        "outputs": meta,
        "source_data_path": str(sd_path),
        "source_data_hash": sd_hash,
    }
