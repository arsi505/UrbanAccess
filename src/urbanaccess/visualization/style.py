"""Academic visual design system for UrbanAccess D09 publication-quality figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt

# Publication widths in inches (85 mm single column, 175 mm double column)
SINGLE_COL_IN: float = 85.0 / 25.4
DOUBLE_COL_IN: float = 175.0 / 25.4
EXPORT_DPI: int = 450

# Color-blind-safe muted academic palette (Okabe-Ito derived)
PALETTE: dict[str, str] = {
    "navy": "#1F4E79",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#009E73",
    "amber": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "slate": "#4D4D4D",
    "grey": "#8C8C8C",
    "lightgrey": "#D9D9D9",
    "bg_tint": "#F5F7FA",
}

METHOD_LABELS: dict[str, str] = {
    "B01_random": "B01 Random",
    "B01_exact_expectation": "B01 Random (Exact Exp.)",
    "B02_support_ranking": "B02 Support",
    "B03_weighted_support_ranking": "B03 Weighted Support",
    "B04_single_scenario_exact": "B04 Single-Scenario",
    "B05_unweighted_multiscenario_exact": "B05 Unweighted Multi",
    "M01_pamps_mean": "M01 PAMPS-Mean",
    "M02_pamps_worst": "M02 PAMPS-Worst",
}

METHOD_ORDER: list[str] = [
    "B01_random",
    "B02_support_ranking",
    "B03_weighted_support_ranking",
    "B04_single_scenario_exact",
    "B05_unweighted_multiscenario_exact",
    "M01_pamps_mean",
    "M02_pamps_worst",
]

METHOD_COLORS: dict[str, str] = {
    "B01_random": PALETTE["grey"],
    "B01_exact_expectation": PALETTE["grey"],
    "B02_support_ranking": PALETTE["sky"],
    "B03_weighted_support_ranking": PALETTE["amber"],
    "B04_single_scenario_exact": PALETTE["purple"],
    "B05_unweighted_multiscenario_exact": PALETTE["teal"],
    "M01_pamps_mean": PALETTE["blue"],
    "M02_pamps_worst": PALETTE["navy"],
}

METHOD_HATCHES: dict[str, str] = {
    "B01_random": "..",
    "B01_exact_expectation": "..",
    "B02_support_ranking": "//",
    "B03_weighted_support_ranking": "\\\\",
    "B04_single_scenario_exact": "xx",
    "B05_unweighted_multiscenario_exact": "--",
    "M01_pamps_mean": "",
    "M02_pamps_worst": "++",
}

METHOD_MARKERS: dict[str, str] = {
    "B01_random": "x",
    "B02_support_ranking": "s",
    "B03_weighted_support_ranking": "^",
    "B04_single_scenario_exact": "D",
    "B05_unweighted_multiscenario_exact": "v",
    "M01_pamps_mean": "o",
    "M02_pamps_worst": "*",
}


def apply_academic_style() -> None:
    """Configure Matplotlib rcParams for clean, publication-grade figures."""
    mpl.use("Agg")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 8.0,
            "axes.titlesize": 9.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.7,
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "text.color": "#1A1A1A",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E5E5E5",
            "grid.linewidth": 0.5,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "svg.fonttype": "path",
            "pdf.fonttype": 42,
        }
    )


def save_figure_variants(
    fig: plt.Figure,
    figures_dir: Path,
    fig_id: str,
    dpi: int = EXPORT_DPI,
) -> dict[str, Any]:
    """Export a Matplotlib figure to PNG, SVG, and vector PDF deterministically."""
    png_dir = figures_dir / "png"
    svg_dir = figures_dir / "svg"
    pdf_dir = figures_dir / "pdf"
    for d in (png_dir, svg_dir, pdf_dir):
        d.mkdir(parents=True, exist_ok=True)

    png_path = png_dir / f"{fig_id}.png"
    svg_path = svg_dir / f"{fig_id}.svg"
    pdf_path = pdf_dir / f"{fig_id}.pdf"

    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.06, metadata={"Date": None})
    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.06,
        metadata={"CreationDate": None, "ModDate": None},
    )
    width_in, height_in = fig.get_size_inches()
    plt.close(fig)
    return {
        "png": str(png_path),
        "svg": str(svg_path),
        "pdf": str(pdf_path),
        "width_inches": round(float(width_in), 3),
        "height_inches": round(float(height_in), 3),
        "dpi": dpi,
    }
