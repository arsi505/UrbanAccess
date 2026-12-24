"""Paired method comparison and win/tie/loss classification utilities."""

import statistics
from typing import Any

import pandas as pd


def compare_methods_paired(
    city_df_a: pd.DataFrame,
    city_df_b: pd.DataFrame,
    metric_col: str = "worst_coverage",
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Compare method A vs method B paired by city_id on `metric_col`."""
    merged = pd.merge(
        city_df_a[["city_id", metric_col]],
        city_df_b[["city_id", metric_col]],
        on="city_id",
        suffixes=("_a", "_b"),
    )
    if len(merged) == 0:
        return {
            "n_cities": 0,
            "mean_diff": 0.0,
            "median_diff": 0.0,
            "wins": 0,
            "ties": 0,
            "losses": 0,
        }

    diffs = (merged[f"{metric_col}_a"] - merged[f"{metric_col}_b"]).tolist()
    wins = sum(1 for d in diffs if d > tol)
    losses = sum(1 for d in diffs if d < -tol)
    ties = len(diffs) - wins - losses

    return {
        "n_cities": len(diffs),
        "mean_diff": float(statistics.mean(diffs)),
        "median_diff": float(statistics.median(diffs)),
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }
