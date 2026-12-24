"""Validation and independent numerical verification for D02 outputs."""

from typing import Any

import numpy as np
import pandas as pd

from urbanaccess.scenarios.definitions import (
    CANONICAL_CATEGORIES,
    CATEGORY_TO_DEFICIT_COL,
    DEFICIT_COLUMNS,
    ScenarioSpec,
)


def validate_processed_tracts(tracts_df: pd.DataFrame, accessibility_fields: list[str]) -> None:
    """Validate schema, composite key uniqueness, GEOID format, and precision."""
    required_meta = [
        "record_id",
        "city_id",
        "geoid",
        "level",
        "popu",
        "lat",
        "lon",
        "geo_group_id",
        "source_provenance",
    ]
    missing = [c for c in [*required_meta, *accessibility_fields] if c not in tracts_df.columns]
    if missing:
        raise ValueError(f"Missing columns in processed tracts dataset: {missing[:5]}")

    if not tracts_df["record_id"].is_unique:
        raise ValueError("Processed tracts record_id is not unique.")
    if tracts_df.duplicated(subset=["city_id", "level", "geoid"]).any():
        raise ValueError("Duplicate (city_id, level, geoid) composite keys detected.")
    if not (tracts_df["level"] == "Tract").all():
        raise ValueError("Non-tract records found in processed tracts dataset.")
    if not tracts_df["geoid"].astype(str).str.fullmatch(r"\d{11}").all():
        raise ValueError("Invalid 11-digit tract GEOID found in processed tracts dataset.")
    if (tracts_df["popu"] < 0).any() or not np.isfinite(tracts_df["popu"]).all():
        raise ValueError("Invalid population values found in processed tracts dataset.")


def validate_transactions_df(tx_df: pd.DataFrame) -> None:
    """Validate binary indicator values and transaction length invariants."""
    for col in DEFICIT_COLUMNS:
        vals = set(tx_df[col].unique().tolist())
        if not vals.issubset({0, 1}):
            raise ValueError(f"Non-binary values in {col}: {vals}")

    expected_len = sum(tx_df[col].astype(int) for col in DEFICIT_COLUMNS)
    if not (tx_df["tx_length"].astype(int) == expected_len).all():
        raise ValueError("tx_length does not equal sum of binary deficiency indicators.")


def independent_numerical_check(
    tracts_df: pd.DataFrame,
    tx_df: pd.DataFrame,
    scenario: ScenarioSpec,
    field_map: dict[tuple[str, int, str], str],
    sample_cities: list[str],
    tol: float = 1e-12,
) -> list[dict[str, Any]]:
    """Independently recompute quantiles and binary indicators using pure Python/Pandas."""
    results: list[dict[str, Any]] = []
    for city_id in sample_cities:
        c_tracts = tracts_df[tracts_df["city_id"] == city_id].sort_values("geoid")
        c_tx = tx_df[tx_df["city_id"] == city_id].sort_values("geoid")

        if scenario.population_policy == "exclude_zero_pop":
            c_tracts = c_tracts[c_tracts["popu"] > 0]

        assert list(c_tracts["record_id"]) == list(c_tx["record_id"]), "Record ID mismatch"
        assert np.allclose(c_tracts["popu"].to_numpy(), c_tx["popu"].to_numpy(), atol=tol)

        for cat in CANONICAL_CATEGORIES:
            field = field_map[(scenario.mode, scenario.travel_time_minutes, cat)]
            vals = c_tracts[field].astype(float).tolist()
            ref_q = float(
                pd.Series(vals).quantile(scenario.percentile / 100.0, interpolation="linear")
            )
            if scenario.comparison_policy == "inclusive_le":
                ref_ind = [1 if v <= ref_q else 0 for v in vals]
            else:
                ref_ind = [1 if v < ref_q else 0 for v in vals]

            prod_ind = c_tx[CATEGORY_TO_DEFICIT_COL[cat]].astype(int).tolist()
            agree = ref_ind == prod_ind
            if not agree:
                raise AssertionError(
                    f"Numerical verification mismatch for {city_id}/{scenario.scenario_id}/{cat}"
                )
            results.append(
                {
                    "city_id": city_id,
                    "scenario_id": scenario.scenario_id,
                    "category": cat,
                    "ref_threshold": ref_q,
                    "records_checked": len(vals),
                    "exact_agreement": agree,
                }
            )
    return results
