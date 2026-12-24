"""Deterministic within-city duplicate detection and conflict quarantine."""

from typing import Any

import pandas as pd


def deduplicate_city_tracts(
    city_id: str,
    tracts_df: pd.DataFrame,
    accessibility_fields: list[str],
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate identical tract records and quarantine any conflicting GEOIDs."""
    df = tracts_df.copy()
    if "_source_row_idx" not in df.columns:
        df["_source_row_idx"] = range(len(df))

    compare_cols = [
        c
        for c in ["level", "geoid", "popu", "lat", "lon", *accessibility_fields]
        if c in df.columns
    ]

    # Sort deterministically by geoid then source row index
    df = df.sort_values(["geoid", "_source_row_idx"], kind="mergesort").reset_index(drop=True)

    dedup_log: list[dict[str, Any]] = []
    quarantined_rows: list[dict[str, Any]] = []
    keep_indices: list[int] = []

    for geoid, grp in df.groupby("geoid", sort=True):
        if len(grp) == 1:
            keep_indices.append(int(grp.index[0]))
            continue

        # Check whether all rows for this geoid are identical across compared research attributes
        first_vals = grp.iloc[0][compare_cols].fillna("__NA__").astype(str).tolist()
        all_identical = all(
            grp.iloc[i][compare_cols].fillna("__NA__").astype(str).tolist() == first_vals
            for i in range(1, len(grp))
        )

        if all_identical:
            retained_idx = int(grp.index[0])
            retained_src = int(grp.iloc[0]["_source_row_idx"])
            keep_indices.append(retained_idx)
            for i in range(1, len(grp)):
                dropped_src = int(grp.iloc[i]["_source_row_idx"])
                dedup_log.append(
                    {
                        "city_id": city_id,
                        "geoid": str(geoid),
                        "retained_source_row": retained_src,
                        "dropped_source_row": dropped_src,
                        "retained_record_id": f"{city_id}::{geoid}",
                        "resolution": "dropped_exact_research_duplicate",
                    }
                )
        else:
            # Never arbitrarily retain the first row when research-relevant values conflict
            for i in range(len(grp)):
                quarantined_rows.append(
                    {
                        "city_id": city_id,
                        "geoid": str(geoid),
                        "source_row": int(grp.iloc[i]["_source_row_idx"]),
                        "exclusion_reason": "conflicting_duplicate_geoid",
                    }
                )

    cleaned = df.loc[keep_indices].sort_values("geoid", kind="mergesort").reset_index(drop=True)
    return cleaned, dedup_log, quarantined_rows
