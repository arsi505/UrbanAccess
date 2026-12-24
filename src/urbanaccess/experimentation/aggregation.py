"""Descriptive summary statistics for Phase D07 (no hypothesis testing)."""

from typing import Any

import numpy as np
import pandas as pd


def summarize_benchmark_table(
    city_df: pd.DataFrame,
    group_cols: list[str],
    metric_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Compute mean, median, std, min, max, valid and undefined counts per group."""
    metrics = metric_cols or ["worst_coverage", "mean_coverage", "mean_pairwise_redundancy"]
    rows: list[dict[str, Any]] = []

    for keys, grp in city_df.groupby(group_cols, sort=True):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        base = dict(zip(group_cols, key_tuple))
        for m in metrics:
            vals = grp[m].dropna().to_numpy(dtype=float)
            n_valid = int(len(vals))
            n_undef = int(grp[m].isna().sum())
            rows.append(
                {
                    **base,
                    "metric": m,
                    "n_valid": n_valid,
                    "n_undefined": n_undef,
                    "mean": float(np.mean(vals)) if n_valid else np.nan,
                    "median": float(np.median(vals)) if n_valid else np.nan,
                    "std": float(np.std(vals, ddof=0)) if n_valid else np.nan,
                    "min": float(np.min(vals)) if n_valid else np.nan,
                    "max": float(np.max(vals)) if n_valid else np.nan,
                }
            )
    return pd.DataFrame(rows)
