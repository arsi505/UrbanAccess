"""F01: Overall PAMPS methodology architecture diagram."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt

from urbanaccess.visualization.style import DOUBLE_COL_IN, PALETTE, save_figure_variants


def generate_f01_architecture(figures_dir: Path) -> dict[str, Any]:
    """Generate vector-based overall PAMPS methodology architecture diagram (F01)."""
    fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN, 4.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    # Background stage containers
    # Stage 1: Data & Preprocessing (all eligible tracts, city-local P35)
    ax.add_patch(
        patches.FancyBboxPatch(
            (1.5, 38.0),
            97.0,
            22.0,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor="#F8FAFC",
            edgecolor="#94A3B8",
            linewidth=0.9,
            linestyle="-",
        )
    )
    ax.text(
        3.0,
        58.2,
        "STAGE 1: DATA INTEGRITY AUDIT & SCENARIO CONSTRUCTION",
        fontsize=7.2,
        fontweight="bold",
        color=PALETTE["navy"],
    )

    # Stage 2: Training-only Discovery & Selection
    ax.add_patch(
        patches.FancyBboxPatch(
            (1.5, 16.5),
            65.0,
            19.5,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor="#F0F7FF",
            edgecolor=PALETTE["blue"],
            linewidth=1.0,
            linestyle="-",
        )
    )
    ax.text(
        3.0,
        34.2,
        "STAGE 2: TRAINING-ONLY DISCOVERY & SELECTION",
        fontsize=6.6,
        fontweight="bold",
        color=PALETTE["blue"],
    )

    # Stage 3: Held-Out Evaluation & Statistical Analysis
    ax.add_patch(
        patches.FancyBboxPatch(
            (68.5, 16.5),
            30.0,
            19.5,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor="#F3FAF7",
            edgecolor=PALETTE["teal"],
            linewidth=1.0,
            linestyle="--",
        )
    )
    ax.text(
        70.0,
        34.2,
        "STAGE 3: HELD-OUT EVAL",
        fontsize=6.6,
        fontweight="bold",
        color=PALETTE["teal"],
    )

    # Stage 4: Bottom Statistical Synthesis
    ax.add_patch(
        patches.FancyBboxPatch(
            (1.5, 1.5),
            97.0,
            12.8,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor="#FFFBF2",
            edgecolor=PALETTE["amber"],
            linewidth=0.9,
        )
    )
    ax.text(
        3.0,
        12.5,
        "STAGE 4: STATISTICAL ANALYSIS, ABLATION & CLAIM VERIFICATION (D08)",
        fontsize=7.0,
        fontweight="bold",
        color="#9A5B00",
    )

    def _box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        subtitle: str = "",
        fc: str = "white",
        ec: str = "#334155",
        lw: float = 0.85,
    ) -> tuple[float, float, float, float]:
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.35,rounding_size=0.8",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
        )
        ax.add_patch(rect)
        if subtitle:
            ax.text(
                x + w / 2,
                y + h * 0.64,
                title,
                ha="center",
                va="center",
                fontsize=6.7,
                fontweight="bold",
                color="#1A1A1A",
            )
            ax.text(
                x + w / 2,
                y + h * 0.28,
                subtitle,
                ha="center",
                va="center",
                fontsize=5.8,
                color="#475569",
            )
        else:
            ax.text(
                x + w / 2,
                y + h / 2,
                title,
                ha="center",
                va="center",
                fontsize=6.7,
                fontweight="bold",
                color="#1A1A1A",
            )
        return (x, y, w, h)

    def _arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#475569") -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "-|>,head_width=0.25,head_length=0.4",
                "color": color,
                "lw": 0.85,
                "shrinkA": 1,
                "shrinkB": 1,
            },
        )

    # Stage 1 boxes (Top row & second row)
    _box(3.0, 47.5, 19.5, 8.2, "1. Spatial Access", "50 cities, 600 metrics")
    _box(25.5, 47.5, 19.5, 8.2, "2. Integrity Audit", "SHA-256, 49 eligible")
    _box(48.0, 47.5, 22.0, 8.2, "3. Census Tract Cohort", "37,360 tracts; 47 geo groups")
    _box(73.0, 47.5, 23.5, 8.2, "4. Four Service Categories", "Grocery, Health, Edu, Social")

    _box(12.0, 39.2, 24.0, 6.4, "5. Transport Scenarios", "Walk / Cycle / Drive (15-90m)")
    _box(40.0, 39.2, 26.0, 6.4, "6. City-Local Percentiles", "P20-P40 (primary P35 <= q)")
    _box(70.0, 39.2, 26.5, 6.4, "7. Deficiency Transactions", "81 Parquet files (binary)")

    _arrow(22.5, 51.6, 25.5, 51.6)
    _arrow(45.0, 51.6, 48.0, 51.6)
    _arrow(70.0, 51.6, 73.0, 51.6)
    _arrow(84.7, 47.5, 84.7, 45.6)
    _arrow(66.0, 42.4, 70.0, 42.4)
    _arrow(36.0, 42.4, 40.0, 42.4)
    _arrow(59.0, 47.5, 24.0, 45.6)

    # Stage 2 boxes (Training only)
    _box(
        3.0,
        24.8,
        18.5,
        7.4,
        "8. Apriori & FP-Growth",
        "min_support = 0.05",
        ec=PALETTE["blue"],
    )
    _box(
        24.5,
        24.8,
        19.0,
        7.4,
        "9. Training Pool P",
        "Union across scenarios",
        ec=PALETTE["blue"],
    )
    _box(
        46.5,
        25.8,
        18.5,
        6.4,
        "10. Benchmarks B01-B05",
        "Random, Support, Exact",
        ec=PALETTE["slate"],
    )
    _box(
        46.5,
        18.0,
        18.5,
        6.4,
        "11. PAMPS M01 & M02",
        "Mean & Worst Pop. Cov.",
        fc="#EBF5FF",
        ec=PALETTE["navy"],
        lw=1.1,
    )
    _box(
        10.0,
        18.0,
        27.0,
        5.5,
        "12. Exact Combination Enumeration",
        "All C(|P|, k) subsets; deterministic ties",
        ec=PALETTE["blue"],
    )

    _arrow(75.0, 39.2, 12.2, 32.2, color=PALETTE["blue"])
    _arrow(21.5, 28.5, 24.5, 28.5, color=PALETTE["blue"])
    _arrow(43.5, 29.0, 46.5, 29.0, color=PALETTE["blue"])
    _arrow(43.5, 27.0, 46.5, 21.5, color=PALETTE["blue"])
    _arrow(37.0, 20.8, 46.5, 20.8, color=PALETTE["blue"])
    _arrow(37.0, 22.0, 46.5, 27.5, color=PALETTE["slate"])

    # Stage 3 boxes (Held-out evaluation)
    _box(
        70.5,
        24.2,
        26.0,
        8.2,
        "13. Grouped-CV Evaluation",
        "47 folds (no train leakage)",
        fc="white",
        ec=PALETTE["teal"],
        lw=1.0,
    )
    _box(
        70.5,
        17.8,
        26.0,
        5.0,
        "Frozen Selections S*",
        "Pop. coverage & redundancy",
        fc="white",
        ec=PALETTE["teal"],
    )
    _arrow(65.0, 28.8, 70.5, 28.8, color=PALETTE["teal"])
    _arrow(65.0, 21.2, 70.5, 20.3, color=PALETTE["teal"])
    _arrow(83.5, 24.2, 83.5, 22.8, color=PALETTE["teal"])
    _arrow(88.0, 39.2, 88.0, 32.4, color=PALETTE["teal"])

    # Stage 4 boxes
    _box(
        4.0,
        3.0,
        29.0,
        7.8,
        "14a. Descriptive & Paired Effects",
        "49 cities & 47 geo groups",
        ec="#B45309",
    )
    _box(
        36.0,
        3.0,
        29.0,
        7.8,
        "14b. Conditional Block Bootstrap",
        "10,000 resamples; Holm tests",
        ec="#B45309",
    )
    _box(
        68.0,
        3.0,
        28.5,
        7.8,
        "14c. Ablations & Claim Registry",
        "E05-E09; Approved/Prohibited",
        ec="#B45309",
    )
    _arrow(83.5, 17.8, 82.0, 10.8, color="#B45309")
    _arrow(33.0, 6.9, 36.0, 6.9, color="#B45309")
    _arrow(65.0, 6.9, 68.0, 6.9, color="#B45309")

    ax.set_title(
        "UrbanAccess / PAMPS End-to-End Methodology Architecture",
        fontsize=9.5,
        fontweight="bold",
        pad=4,
    )
    meta = save_figure_variants(fig, figures_dir, "F01_methodology_architecture")
    return {"fig_id": "F01", "outputs": meta, "source_data_path": None}
