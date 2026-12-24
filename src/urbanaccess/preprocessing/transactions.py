"""Binary accessibility deficiency transaction construction."""

from typing import Any

import numpy as np
import pandas as pd

from urbanaccess.scenarios.definitions import (
    CANONICAL_CATEGORIES,
    CATEGORY_TO_DEFICIT_COL,
    DEFICIT_COLUMNS,
    ScenarioSpec,
)


def build_city_scenario_transactions(
    city_df: pd.DataFrame,
    scenario: ScenarioSpec,
    thresholds: dict[str, float],
    field_map: dict[tuple[str, int, str], str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct canonical binary deficiency transactions for one city and scenario."""
    if scenario.population_policy == "exclude_zero_pop":
        cohort_df = city_df[city_df["popu"] > 0].reset_index(drop=True)
    else:
        cohort_df = city_df.reset_index(drop=True)

    tx = pd.DataFrame(
        {
            "record_id": cohort_df["record_id"].astype(str),
            "city_id": cohort_df["city_id"].astype(str),
            "geoid": cohort_df["geoid"].astype(str),
            "scenario_id": scenario.scenario_id,
            "popu": cohort_df["popu"].to_numpy(dtype=np.float64),
        }
    )

    total_len = np.zeros(len(cohort_df), dtype=np.uint8)
    for category in CANONICAL_CATEGORIES:
        field = field_map[(scenario.mode, scenario.travel_time_minutes, category)]
        vals = cohort_df[field].to_numpy(dtype=np.float64)
        q_val = thresholds[category]
        if scenario.comparison_policy == "inclusive_le":
            indicator = (vals <= q_val).astype(np.uint8)
        else:
            indicator = (vals < q_val).astype(np.uint8)
        col_name = CATEGORY_TO_DEFICIT_COL[category]
        tx[col_name] = indicator
        total_len = total_len + indicator

    tx["tx_length"] = total_len

    length_counts = {
        f"len_{k}_count": int((total_len == k).sum()) for k in range(len(CANONICAL_CATEGORIES) + 1)
    }
    summary = {
        "city_id": str(cohort_df["city_id"].iloc[0]) if len(cohort_df) > 0 else "",
        "scenario_id": scenario.scenario_id,
        "total_transactions": int(len(tx)),
        "total_population": float(tx["popu"].sum()),
        **length_counts,
        **{f"{col}_count": int(tx[col].sum()) for col in DEFICIT_COLUMNS},
    }
    return tx, summary
