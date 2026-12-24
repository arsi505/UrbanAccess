"""Statistical summaries for E06 travel time, E07 percentile, and E08 length/budget."""

from typing import Any

import pandas as pd


def summarize_sensitivity_by_config(
    df: pd.DataFrame,
    primary_m01_worst: float,
    has_procedure: bool = False,
) -> pd.DataFrame:
    """Summarize sensitivity results and delta relative to primary 30m P35 M01 worst."""
    sub = df[df["metric"] == "worst_coverage"].copy()
    sub["delta_vs_primary_m01_pp"] = (sub["mean"] - primary_m01_worst) * 100.0
    cols = ["config_id"]
    if has_procedure and "procedure" in sub.columns:
        cols.append("procedure")
    cols.extend(
        ["method_id", "n_valid", "mean", "median", "std", "min", "max", "delta_vs_primary_m01_pp"]
    )
    return sub[cols].sort_values(cols[:3]).reset_index(drop=True)


def summarize_e02_performance(e02_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute relative runtime ratios vs fastest algorithm per E02 dataset."""
    rows: list[dict[str, Any]] = []
    for label, grp in e02_df.groupby("dataset_label", sort=True):
        min_rt = float(grp["median_runtime_ms"].min())
        for _, r in grp.iterrows():
            rows.append(
                {
                    "dataset_type": r["dataset_type"],
                    "dataset_label": label,
                    "algorithm": r["algorithm"],
                    "n_transactions": int(r["n_transactions"]),
                    "vocab_size": int(r["vocab_size"]),
                    "frequent_itemsets": int(r["frequent_itemsets"]),
                    "median_runtime_ms": float(r["median_runtime_ms"]),
                    "iqr_runtime_ms": float(r["iqr_runtime_ms"]),
                    "runtime_ratio_vs_fastest": round(float(r["median_runtime_ms"]) / min_rt, 3),
                    "peak_traced_python_alloc_kb": float(r["peak_traced_python_alloc_kb"]),
                }
            )
    return rows
