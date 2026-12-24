"""Urban area inventory builder."""

from typing import Any

import pandas as pd

from urbanaccess.ingestion.archive import ArchiveMemberInfo


def build_city_inventory_row(
    member: ArchiveMemberInfo,
    df: pd.DataFrame,
    schema_record: dict[str, Any],
    parsing_error: str = "",
) -> dict[str, Any]:
    """Build a deterministic inventory row for one urban area without mixing levels."""
    levels = df["level"].value_counts(dropna=False).to_dict() if "level" in df.columns else {}

    pop_by_level: dict[str, float] = {}
    if "level" in df.columns and "popu" in df.columns:
        pop_num = pd.to_numeric(df["popu"], errors="coerce")
        for lvl in ("Tract", "BG", "County"):
            mask = df["level"] == lvl
            if mask.any():
                pop_by_level[lvl] = float(pop_num[mask].fillna(0.0).sum())
            else:
                pop_by_level[lvl] = 0.0
    else:
        pop_by_level = {"Tract": 0.0, "BG": 0.0, "County": 0.0}

    return {
        "city_id": member.city_id,
        "member_name": member.member_name,
        "compression_format": member.compression_format,
        "zip_compress_size_bytes": member.zip_compress_size,
        "zip_file_size_bytes": member.zip_file_size,
        "sha256_compressed": member.sha256_compressed,
        "total_records": int(len(df)),
        "total_columns": schema_record["total_columns"],
        "metadata_column_count": schema_record["metadata_column_count"],
        "accessibility_column_count": schema_record["accessibility_column_count"],
        "metadata_columns": schema_record["metadata_columns"],
        "aggregation_levels": "|".join(sorted(str(k) for k in levels.keys())),
        "tract_count": int(levels.get("Tract", 0)),
        "bg_count": int(levels.get("BG", 0)),
        "county_count": int(levels.get("County", 0)),
        "tract_population_sum": pop_by_level["Tract"],
        "bg_population_sum": pop_by_level["BG"],
        "county_population_sum": pop_by_level["County"],
        "missing_required_metrics_count": schema_record["missing_required_count"],
        "parsing_error": parsing_error,
        "schema_discrepancies": (
            f"missing_req={schema_record['missing_required_count']};"
            f"missing_cat={schema_record['missing_catalog_count']};"
            f"dup_cols={schema_record['duplicate_column_count']};"
            f"order_match={schema_record['order_matches_reference']}"
        ),
    }
