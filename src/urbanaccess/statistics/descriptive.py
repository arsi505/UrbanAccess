"""Descriptive statistical summaries with quartiles and IQR."""

from typing import Any

import numpy as np
import pandas as pd


def compute_descriptive_stats(
    df: pd.DataFrame,
    group_cols: list[str],
    metric_cols: list[str],
) -> pd.DataFrame:
    """Compute n_valid, n_undefined, mean, median, std, min, max, Q1, Q3, and IQR."""
    rows: list[dict[str, Any]] = []
    for keys, grp in df.groupby(group_cols, sort=True):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        base = dict(zip(group_cols, key_tuple))
        for m in metric_cols:
            if m not in grp.columns:
                continue
            vals = grp[m].dropna().to_numpy(dtype=np.float64)
            n_valid = int(len(vals))
            n_undef = int(grp[m].isna().sum())
            if n_valid > 0:
                q1, med, q3 = np.percentile(vals, [25.0, 50.0, 75.0])
                rows.append(
                    {
                        **base,
                        "metric": m,
                        "n_valid": n_valid,
                        "n_undefined": n_undef,
                        "mean": float(np.mean(vals)),
                        "median": float(med),
                        "std": float(np.std(vals, ddof=1)) if n_valid > 1 else 0.0,
                        "min": float(np.min(vals)),
                        "q1": float(q1),
                        "q3": float(q3),
                        "iqr": float(q3 - q1),
                        "max": float(np.max(vals)),
                    }
                )
            else:
                rows.append(
                    {
                        **base,
                        "metric": m,
                        "n_valid": 0,
                        "n_undefined": n_undef,
                        "mean": np.nan,
                        "median": np.nan,
                        "std": np.nan,
                        "min": np.nan,
                        "q1": np.nan,
                        "q3": np.nan,
                        "iqr": np.nan,
                        "max": np.nan,
                    }
                )
    return pd.DataFrame(rows)
