"""Explicit population aggregation functions distinguishing pooled vs macro-averaged metrics."""

import math
from typing import Any

import numpy as np
import pandas as pd

from urbanaccess.evaluation.primitives import (
    mean_scenario_coverage,
    unweighted_union_coverage,
    weighted_union_coverage,
    worst_case_scenario_coverage,
)


def compute_all_aggregations(
    city_eval_df: pd.DataFrame,
    pooled_scenario_covs: dict[str, float],
    scenarios: list[str],
) -> dict[str, Any]:
    """Compute and clearly label all five aggregation quantities A-E."""
    # A. Pooled membership coverage (mean across scenarios of pooled coverages)
    pooled_mean = mean_scenario_coverage(pooled_scenario_covs)
    # C. Worst-case pooled scenario coverage
    pooled_worst = worst_case_scenario_coverage(pooled_scenario_covs)

    if len(city_eval_df) == 0:
        return {
            "A_pooled_mean_coverage": pooled_mean,
            "B_macro_city_mean_coverage": math.nan,
            "C_pooled_worst_coverage": pooled_worst,
            "D_macro_city_worst_coverage": math.nan,
            "E_worst_of_macro_scenarios": math.nan,
            "macro_by_scenario": {s: math.nan for s in scenarios},
        }

    # B. Macro-average city coverage
    macro_city_mean = float(city_eval_df["mean_coverage"].mean())
    # D. Macro-average city-level worst-case coverage (historical pilot primary metric)
    macro_city_worst = float(city_eval_df["worst_coverage"].mean())
    # E. Worst scenario of macro-average coverage
    macro_by_scen = {s: float(city_eval_df[f"cov_{s}"].mean()) for s in scenarios}
    worst_of_macro = worst_case_scenario_coverage(macro_by_scen)

    return {
        "A_pooled_mean_coverage": pooled_mean,
        "B_macro_city_mean_coverage": macro_city_mean,
        "C_pooled_worst_coverage": pooled_worst,
        "D_macro_city_worst_coverage": macro_city_worst,
        "E_worst_of_macro_scenarios": worst_of_macro,
        "macro_by_scenario": macro_by_scen,
    }


def aggregate_by_geographical_group(
    city_eval_df: pd.DataFrame,
    city_to_group: dict[str, str],
    scenarios: list[str],
) -> pd.DataFrame:
    """Aggregate city-level evaluation metrics to geographical connected-component groups."""
    if len(city_eval_df) == 0:
        return pd.DataFrame()
    df = city_eval_df.copy()
    df["geo_group_id"] = df["city_id"].map(city_to_group)
    agg_cols = ["mean_coverage", "worst_coverage", *[f"cov_{s}" for s in scenarios]]
    return df.groupby("geo_group_id", as_index=False)[agg_cols].mean()


def compute_city_scenario_metrics(
    city_id: str,
    scenario_masks: dict[str, list[np.ndarray]],
    weights: np.ndarray,
    scenarios: list[str],
) -> dict[str, Any]:
    """Compute weighted, unweighted, and redundancy metrics for a single evaluation city."""
    total_pop = float(np.sum(weights, dtype=np.float64))
    w_covs: dict[str, float] = {}
    u_covs: dict[str, float] = {}

    for sid in scenarios:
        masks = scenario_masks[sid]
        w_covs[sid] = weighted_union_coverage(masks, weights)
        u_covs[sid] = unweighted_union_coverage(masks)

    return {
        "city_id": city_id,
        "n_tracts": int(len(weights)),
        "total_population": total_pop,
        "mean_coverage": mean_scenario_coverage(w_covs),
        "worst_coverage": worst_case_scenario_coverage(w_covs),
        "unweighted_worst_coverage": worst_case_scenario_coverage(u_covs),
        **{f"cov_{sid}": w_covs[sid] for sid in scenarios},
        **{f"ucov_{sid}": u_covs[sid] for sid in scenarios},
    }
