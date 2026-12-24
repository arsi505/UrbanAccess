"""Census tract filtering, type preservation, and missing/invalid record exclusion."""

import re
from typing import Any

import numpy as np
import pandas as pd

from urbanaccess.preprocessing.deduplication import deduplicate_city_tracts

TRACT_GEOID_RE = re.compile(r"^\d{11}$")


def clean_city_tracts(
    city_id: str,
    raw_df: pd.DataFrame,
    accessibility_fields: list[str],
    source_provenance: str,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Filter to census tracts, preserve GEOIDs, deduplicate, and exclude invalid rows."""
    df = raw_df.copy()
    df["_source_row_idx"] = range(len(df))

    total_source_rows = int(len(df))
    tracts = df[df["level"] == "Tract"].copy()
    tract_rows_raw = int(len(tracts))

    # Preserve GEOID as stripped string
    tracts["geoid"] = tracts["geoid"].astype(str).str.strip()

    # Deduplicate identical research records & quarantine conflicting GEOIDs
    dedup_tracts, dedup_log, excluded_rows = deduplicate_city_tracts(
        city_id, tracts, accessibility_fields
    )

    # Validate GEOID format, population, and required accessibility fields without imputation
    valid_mask = dedup_tracts["geoid"].str.fullmatch(TRACT_GEOID_RE)

    pop_num = pd.to_numeric(dedup_tracts["popu"], errors="coerce")
    valid_pop = np.isfinite(pop_num) & (pop_num >= 0)

    acc_df = dedup_tracts[accessibility_fields].apply(pd.to_numeric, errors="coerce")
    valid_acc = np.isfinite(acc_df).all(axis=1)

    keep_mask = valid_mask & valid_pop & valid_acc

    for idx, row in dedup_tracts[~keep_mask].iterrows():
        reasons: list[str] = []
        if not valid_mask.loc[idx]:
            reasons.append("invalid_geoid")
        if not valid_pop.loc[idx]:
            reasons.append("invalid_or_missing_population")
        if not valid_acc.loc[idx]:
            reasons.append("missing_or_nonfinite_accessibility")
        excluded_rows.append(
            {
                "city_id": city_id,
                "geoid": str(row["geoid"]),
                "source_row": int(row["_source_row_idx"]),
                "exclusion_reason": ";".join(reasons),
            }
        )

    clean_df = dedup_tracts.loc[keep_mask].copy().reset_index(drop=True)

    # Construct canonical typed DataFrame
    out = pd.DataFrame(
        {
            "record_id": [f"{city_id}::{g}" for g in clean_df["geoid"]],
            "city_id": city_id,
            "geoid": clean_df["geoid"].astype(str),
            "level": "Tract",
            "popu": pd.to_numeric(clean_df["popu"], errors="raise").astype(np.float64),
            "lat": (
                pd.to_numeric(clean_df["lat"], errors="coerce").astype(np.float64)
                if "lat" in clean_df.columns
                else np.nan
            ),
            "lon": (
                pd.to_numeric(clean_df["lon"], errors="coerce").astype(np.float64)
                if "lon" in clean_df.columns
                else np.nan
            ),
            "source_provenance": source_provenance,
        }
    )

    for field in accessibility_fields:
        out[field] = pd.to_numeric(clean_df[field], errors="raise").astype(np.float64)

    if not out["record_id"].is_unique:
        raise ValueError(f"Duplicate composite record_id in {city_id} after cleaning.")

    cohort_summary = {
        "city_id": city_id,
        "total_source_rows": total_source_rows,
        "raw_tract_rows": tract_rows_raw,
        "duplicates_removed": len(dedup_log),
        "invalid_or_conflicting_excluded": len(excluded_rows),
        "eligible_tracts": int(len(out)),
        "zero_population_tracts": int((out["popu"] == 0).sum()),
        "total_population": float(out["popu"].sum()),
    }
    return out, dedup_log, excluded_rows, cohort_summary
