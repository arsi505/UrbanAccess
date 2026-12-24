"""Schema validation and cross-city metric availability auditing."""

from typing import Any

import pandas as pd

EXPECTED_METADATA_COLUMNS = [
    "geoid",
    "level",
    "county",
    "lat",
    "lon",
    "popu",
    "labor",
    "njobs",
    "npois",
    "nevcs",
]


def audit_city_schema(
    city_id: str,
    df: pd.DataFrame,
    raw_columns: list[str],
    catalog_fields: set[str],
    required_fields: list[str],
    reference_columns: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, bool]]:
    """Audit a city DataFrame's schema against the official metric catalog."""
    seen: set[str] = set()
    duplicate_columns: list[str] = []
    for col in raw_columns:
        if col in seen:
            duplicate_columns.append(col)
        seen.add(col)

    col_set = set(raw_columns)
    metadata_cols = [c for c in raw_columns if c not in catalog_fields]
    accessibility_cols = [c for c in raw_columns if c in catalog_fields]

    missing_catalog = sorted(catalog_fields - col_set)
    missing_required = [c for c in required_fields if c not in col_set]
    unexpected_metadata = sorted(set(metadata_cols) - set(EXPECTED_METADATA_COLUMNS))
    missing_metadata = sorted(set(EXPECTED_METADATA_COLUMNS) - col_set)

    order_matches_reference = (
        True if reference_columns is None else (raw_columns == reference_columns)
    )

    # Check malformed numerical values on popu and present required accessibility fields
    malformed_numeric_cols: list[str] = []
    malformed_numeric_cells = 0
    cols_to_check = (["popu"] if "popu" in df.columns else []) + [
        c for c in required_fields if c in df.columns
    ]
    for col in cols_to_check:
        series = df[col]
        non_empty = series.notna() & (series.astype(str).str.strip() != "")
        if non_empty.any():
            parsed = pd.to_numeric(series[non_empty], errors="coerce")
            bad_count = int(parsed.isna().sum())
            if bad_count > 0:
                malformed_numeric_cols.append(col)
                malformed_numeric_cells += bad_count

    availability = {
        field: (field in col_set and bool(df[field].notna().any()))
        for field in required_fields
    }

    schema_record = {
        "city_id": city_id,
        "total_columns": len(raw_columns),
        "metadata_column_count": len(metadata_cols),
        "accessibility_column_count": len(accessibility_cols),
        "metadata_columns": "|".join(metadata_cols),
        "duplicate_column_count": len(duplicate_columns),
        "duplicate_columns": "|".join(duplicate_columns),
        "missing_catalog_count": len(missing_catalog),
        "missing_required_count": len(missing_required),
        "missing_required_fields": "|".join(missing_required),
        "missing_metadata_fields": "|".join(missing_metadata),
        "unexpected_metadata_fields": "|".join(unexpected_metadata),
        "order_matches_reference": order_matches_reference,
        "malformed_numeric_cells": malformed_numeric_cells,
        "malformed_numeric_columns": "|".join(malformed_numeric_cols),
    }
    return schema_record, availability
