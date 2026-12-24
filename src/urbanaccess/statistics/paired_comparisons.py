"""Matched paired method comparisons across cities and geographical groups."""

from typing import Any

import numpy as np
import pandas as pd


def compute_paired_comparison(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    unit_col: str,
    metric_col: str,
    lower_is_better: bool = False,
    tol: float = 1e-12,
) -> tuple[dict[str, Any], np.ndarray]:
    """Compute matched paired differences (A - B) and win/tie/loss counts."""
    merged = pd.merge(
        df_a[[unit_col, metric_col]],
        df_b[[unit_col, metric_col]],
        on=unit_col,
        suffixes=("_a", "_b"),
    ).dropna()

    if len(merged) == 0:
        return (
            {
                "n_units": 0,
                "mean_a": np.nan,
                "mean_b": np.nan,
                "mean_diff": np.nan,
                "median_diff": np.nan,
                "std_diff": np.nan,
                "min_diff": np.nan,
                "max_diff": np.nan,
                "pct_point_diff": np.nan,
                "relative_improvement_pct": np.nan,
                "wins_a": 0,
                "ties": 0,
                "losses_a": 0,
                "proportion_improved": np.nan,
            },
            np.array([], dtype=np.float64),
        )

    vals_a = merged[f"{metric_col}_a"].to_numpy(dtype=np.float64)
    vals_b = merged[f"{metric_col}_b"].to_numpy(dtype=np.float64)
    diffs = vals_a - vals_b
    mean_a = float(np.mean(vals_a))
    mean_b = float(np.mean(vals_b))
    mean_diff = float(np.mean(diffs))

    if lower_is_better:
        wins = int(np.sum(diffs < -tol))
        losses = int(np.sum(diffs > tol))
        rel_imp = ((-mean_diff) / mean_b * 100.0) if mean_b > 0.0 else np.nan
    else:
        wins = int(np.sum(diffs > tol))
        losses = int(np.sum(diffs < -tol))
        rel_imp = (mean_diff / mean_b * 100.0) if mean_b > 0.0 else np.nan

    ties = int(len(diffs) - wins - losses)
    return (
        {
            "n_units": int(len(diffs)),
            "mean_a": mean_a,
            "mean_b": mean_b,
            "mean_diff": mean_diff,
            "median_diff": float(np.median(diffs)),
            "std_diff": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
            "min_diff": float(np.min(diffs)),
            "max_diff": float(np.max(diffs)),
            "pct_point_diff": mean_diff * 100.0,
            "relative_improvement_pct": float(rel_imp) if not np.isnan(rel_imp) else np.nan,
            "wins_a": wins,
            "ties": ties,
            "losses_a": losses,
            "proportion_improved": wins / len(diffs),
        },
        diffs,
    )
