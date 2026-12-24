"""Interpretable paired effect-size calculations."""

from typing import Any

import numpy as np
from scipy.stats import rankdata


def compute_paired_effect_sizes(
    diffs: np.ndarray,
    mean_b: float,
    lower_is_better: bool = False,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Compute percentage-point, relative, rank-biserial, and standardized dz effect sizes."""
    if len(diffs) == 0:
        return {
            "mean_diff_pp": np.nan,
            "median_diff_pp": np.nan,
            "relative_change_pct": np.nan,
            "rank_biserial_r": np.nan,
            "standardized_dz": np.nan,
            "effect_status": "empty_sample",
        }

    mean_d = float(np.mean(diffs))
    med_d = float(np.median(diffs))
    sd_d = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    rel_pct = (mean_d / mean_b * 100.0) if mean_b > 0.0 else np.nan

    if np.all(np.abs(diffs) <= tol):
        return {
            "mean_diff_pp": 0.0,
            "median_diff_pp": 0.0,
            "relative_change_pct": 0.0,
            "rank_biserial_r": 0.0,
            "standardized_dz": np.nan,
            "effect_status": "exact_observed_equality",
        }

    dz = mean_d / sd_d if sd_d > tol else np.nan
    oriented = -diffs if lower_is_better else diffs
    nz = oriented[np.abs(oriented) > tol]
    if len(nz) > 0:
        ranks = rankdata(np.abs(nz))
        w_pos = float(np.sum(ranks[nz > 0]))
        w_neg = float(np.sum(ranks[nz < 0]))
        total_r = w_pos + w_neg
        r_rb = (w_pos - w_neg) / total_r if total_r > 0.0 else 0.0
    else:
        r_rb = 0.0

    return {
        "mean_diff_pp": mean_d * 100.0,
        "median_diff_pp": med_d * 100.0,
        "relative_change_pct": float(rel_pct) if not np.isnan(rel_pct) else np.nan,
        "rank_biserial_r": float(r_rb),
        "standardized_dz": float(dz) if not np.isnan(dz) else np.nan,
        "effect_status": "computed",
    }
