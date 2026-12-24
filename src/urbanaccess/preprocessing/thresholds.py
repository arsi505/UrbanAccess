"""City-specific percentile threshold calculation and tie diagnostics."""

from typing import Any

import numpy as np
import pandas as pd

from urbanaccess.scenarios.definitions import CANONICAL_CATEGORIES, ScenarioSpec


def compute_city_scenario_thresholds(
    city_df: pd.DataFrame,
    scenario: ScenarioSpec,
    field_map: dict[tuple[str, int, str], str],
) -> tuple[dict[str, float], list[dict[str, Any]], list[dict[str, Any]]]:
    """Calculate city-specific linear quantiles and tie diagnostics for one scenario."""
    city_id = str(city_df["city_id"].iloc[0])

    if scenario.population_policy == "exclude_zero_pop":
        cohort_df = city_df[city_df["popu"] > 0]
    else:
        cohort_df = city_df

    n_eligible = int(len(cohort_df))
    thresholds: dict[str, float] = {}
    threshold_rows: list[dict[str, Any]] = []
    tie_rows: list[dict[str, Any]] = []

    for category in CANONICAL_CATEGORIES:
        field = field_map[(scenario.mode, scenario.travel_time_minutes, category)]
        vals = cohort_df[field].to_numpy(dtype=np.float64)

        if n_eligible == 0:
            q_val = float("nan")
            n_below = n_equal = n_above = n_deficient = 0
            realized_pct = 0.0
            is_zero = False
            is_const = True
        else:
            q_val = float(np.quantile(vals, scenario.percentile / 100.0, method="linear"))
            n_below = int((vals < q_val).sum())
            n_equal = int((vals == q_val).sum())
            n_above = int((vals > q_val).sum())
            if scenario.comparison_policy == "inclusive_le":
                n_deficient = n_below + n_equal
            else:
                n_deficient = n_below
            realized_pct = round(n_deficient / n_eligible * 100.0, 4)
            is_zero = q_val == 0.0
            is_const = bool(np.min(vals) == np.max(vals))

        thresholds[category] = q_val
        diff_pct = round(realized_pct - scenario.percentile, 4)
        all_def = n_eligible > 0 and n_deficient == n_eligible
        none_def = n_eligible > 0 and n_deficient == 0

        threshold_rows.append(
            {
                "city_id": city_id,
                "scenario_id": scenario.scenario_id,
                "category": category,
                "field": field,
                "mode": scenario.mode,
                "travel_time_minutes": scenario.travel_time_minutes,
                "nominal_percentile": scenario.percentile,
                "comparison_policy": scenario.comparison_policy,
                "population_policy": scenario.population_policy,
                "quantile_method": "numpy.quantile(method='linear')",
                "threshold_value": q_val,
                "eligible_count": n_eligible,
            }
        )

        tie_rows.append(
            {
                "city_id": city_id,
                "scenario_id": scenario.scenario_id,
                "category": category,
                "nominal_percentile": scenario.percentile,
                "comparison_policy": scenario.comparison_policy,
                "threshold_value": q_val,
                "eligible_count": n_eligible,
                "n_below": n_below,
                "n_equal": n_equal,
                "n_above": n_above,
                "n_deficient": n_deficient,
                "realized_deficiency_pct": realized_pct,
                "diff_from_nominal_pct": diff_pct,
                "is_zero_threshold": is_zero,
                "is_constant_metric": is_const,
                "all_deficient": all_def,
                "none_deficient": none_def,
            }
        )

    return thresholds, threshold_rows, tie_rows
