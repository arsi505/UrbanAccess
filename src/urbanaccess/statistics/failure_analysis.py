"""Negative-result and failure-case statistical investigation."""

from typing import Any

import pandas as pd


def investigate_negative_cities(
    primary_city_df: pd.DataFrame,
    baseline_id: str = "B02_support_ranking",
    tol: float = 1e-12,
) -> list[dict[str, Any]]:
    """Inspect all cities where M01_pamps_mean underperformed `baseline_id` on worst_coverage."""
    m01 = primary_city_df[primary_city_df["method_id"] == "M01_pamps_mean"]
    base = primary_city_df[primary_city_df["method_id"] == baseline_id]
    merged = pd.merge(m01, base, on="city_id", suffixes=("_m01", "_base"))
    losses = merged[merged["worst_coverage_m01"] < merged["worst_coverage_base"] - tol].sort_values(
        "city_id"
    )

    rows: list[dict[str, Any]] = []
    for _, r in losses.iterrows():
        rows.append(
            {
                "city_id": r["city_id"],
                "eval_group": r["eval_group_m01"],
                "n_tracts": int(r["n_tracts_m01"]),
                "total_population": float(r["total_population_m01"]),
                "baseline_compared": baseline_id,
                "m01_worst": float(r["worst_coverage_m01"]),
                "baseline_worst": float(r["worst_coverage_base"]),
                "worst_delta_pp": (float(r["worst_coverage_m01"]) - float(r["worst_coverage_base"]))
                * 100.0,
                "m01_walk": float(r["cov_walking_30m_p35_m01"]),
                "m01_cycle": float(r["cov_cycling_30m_p35_m01"]),
                "m01_drive": float(r["cov_driving_30m_p35_m01"]),
                "base_walk": float(r["cov_walking_30m_p35_base"]),
                "base_cycle": float(r["cov_cycling_30m_p35_base"]),
                "base_drive": float(r["cov_driving_30m_p35_base"]),
                "m01_redundancy": float(r["mean_pairwise_redundancy_m01"]),
                "base_redundancy": float(r["mean_pairwise_redundancy_base"]),
            }
        )
    return rows
