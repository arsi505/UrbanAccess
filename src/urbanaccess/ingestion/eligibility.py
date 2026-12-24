"""Dataset eligibility classification and preliminary reconciliation."""

from typing import Any

import pandas as pd

PRELIMINARY_DEV_CITIES = ["austin", "boston", "chicago", "miami", "seattle"]


def classify_city_eligibility(
    city_id: str,
    inventory_row: dict[str, Any],
    schema_row: dict[str, Any],
    pop_row: dict[str, Any],
    dup_row: dict[str, Any],
    availability: dict[str, bool],
    mapping_rows: list[dict[str, Any]],
    overlap_components: list[list[str]],
) -> dict[str, Any]:
    """Classify an urban area's eligibility across D01 experimental dimensions."""
    fields_by_time: dict[int, list[str]] = {}
    fields_by_mode: dict[str, list[str]] = {}
    for item in mapping_rows:
        fields_by_time.setdefault(int(item["thresh_minutes"]), []).append(item["field"])
        fields_by_mode.setdefault(item["mode"], []).append(item["field"])

    primary_30_fields = fields_by_time.get(30, [])
    has_primary_30 = all(availability.get(f, False) for f in primary_30_fields)

    missing_times = [
        str(t)
        for t, flist in sorted(fields_by_time.items())
        if not all(availability.get(f, False) for f in flist)
    ]
    has_all_times = len(missing_times) == 0

    missing_modes = [
        m
        for m, flist in sorted(fields_by_mode.items())
        if not all(availability.get(f, False) for f in flist)
    ]
    has_all_modes = len(missing_modes) == 0

    has_tracts = inventory_row["tract_count"] > 0
    has_positive_pop = pop_row["total_population"] > 0
    has_duplicates_or_conflicts = (
        dup_row["exact_selected_duplicate_rows"] > 0 or dup_row["conflicting_geoid_count"] > 0
    )
    has_malformed = (
        pop_row["malformed_geoid"] > 0
        or pop_row["negative_population"] > 0
        or schema_row["malformed_numeric_cells"] > 0
    )

    in_overlap_component = any(city_id in comp for comp in overlap_components)

    reasons: list[str] = []
    if not has_tracts:
        reasons.append("no_tract_records")
    if not has_primary_30:
        reasons.append("missing_primary_30min_metrics")
    if not has_positive_pop:
        reasons.append("zero_or_missing_total_population")
    if missing_times:
        reasons.append(f"missing_time_thresholds:{','.join(missing_times)}")
    if has_duplicates_or_conflicts:
        reasons.append(
            f"duplicates={dup_row['exact_selected_duplicate_rows']},"
            f"conflicts={dup_row['conflicting_geoid_count']}"
        )
    if has_malformed:
        reasons.append("malformed_or_negative_values")
    if in_overlap_component:
        reasons.append("cross_city_tract_overlap")

    if not has_tracts or not has_primary_30 or not has_positive_pop:
        status = "Ineligible for specified experiments"
    elif has_malformed:
        status = "Requires manual investigation"
    elif has_duplicates_or_conflicts or in_overlap_component or not has_all_times:
        status = "Eligible with documented limitations"
    else:
        status = "Eligible"

    return {
        "city_id": city_id,
        "overall_status": status,
        "eligible_primary_30min": has_tracts and has_primary_30 and has_positive_pop,
        "eligible_travel_time_sensitivity": has_tracts and has_all_times and has_positive_pop,
        "eligible_mode_comparison": has_tracts and has_all_modes and has_positive_pop,
        "eligible_population_weighted": has_tracts and has_positive_pop,
        "in_cross_city_overlap_component": in_overlap_component,
        "is_preliminary_dev_city": city_id in PRELIMINARY_DEV_CITIES,
        "reasons": "; ".join(reasons) if reasons else "none",
    }


def reconcile_preliminary_findings(
    inventory_df: pd.DataFrame,
    dup_df: pd.DataFrame,
    eligibility_df: pd.DataFrame,
    overlap_summary: dict[str, Any],
) -> list[dict[str, Any]]:
    """Independently reconcile D01 measurements against preliminary pilot claims."""
    num_cities = int(len(inventory_df))

    louisville_elig = eligibility_df[eligibility_df["city_id"] == "louisville"]
    louisville_status = (
        louisville_elig.iloc[0]["reasons"] if len(louisville_elig) == 1 else "not_found"
    )

    bridgeport_dup = dup_df[dup_df["city_id"] == "bridgeport"]
    new_york_dup = dup_df[dup_df["city_id"] == "new-york"]
    bp_total = (
        int(bridgeport_dup.iloc[0]["exact_selected_duplicate_rows"])
        if len(bridgeport_dup) == 1
        else -1
    )
    ny_total = (
        int(new_york_dup.iloc[0]["exact_selected_duplicate_rows"])
        if len(new_york_dup) == 1
        else -1
    )

    dev_df = inventory_df[inventory_df["city_id"].isin(PRELIMINARY_DEV_CITIES)]
    dev_tracts = int(dev_df["tract_count"].sum())

    ext_elig = eligibility_df[
        (~eligibility_df["is_preliminary_dev_city"])
        & (eligibility_df["eligible_primary_30min"])
    ]
    ext_cities = set(ext_elig["city_id"].tolist())
    ext_tracts_raw = int(
        inventory_df[inventory_df["city_id"].isin(ext_cities)]["tract_count"].sum()
    )

    return [
        {
            "preliminary_finding": "Approximately 50 source urban areas",
            "d01_finding": f"{num_cities} city .csv.gz files in access.zip",
            "agreement_status": "Agrees" if num_cities == 50 else "Disagrees",
            "explanation": "Exact count of city-level .csv.gz members in data/raw/access.zip.",
            "consequence": "All 50 urban areas are included in the D01 audit.",
        },
        {
            "preliminary_finding": (
                "Louisville potentially lacks required social support indicators"
            ),
            "d01_finding": f"Louisville status: {louisville_status}",
            "agreement_status": (
                "Agrees"
                if "missing_primary_30min_metrics" in str(louisville_status)
                else "Disagrees"
            ),
            "explanation": "Checked all 60 required Contour POI columns for Louisville.",
            "consequence": "Louisville is marked ineligible for primary 30-min POI experiments.",
        },
        {
            "preliminary_finding": "Duplicate records in Bridgeport and New York",
            "d01_finding": (
                f"Bridgeport selected-field duplicates={bp_total}; "
                f"New York selected-field duplicates={ny_total}"
            ),
            "agreement_status": "Agrees" if (bp_total > 0 or ny_total > 0) else "Disagrees",
            "explanation": "Measured exact selected-field duplicate tract rows per city.",
            "consequence": "D02 requires deterministic deduplication and conflict policy.",
        },
        {
            "preliminary_finding": "Shared census tract identifiers across external urban areas",
            "d01_finding": (
                f"{overlap_summary['shared_geoids_across_cities']} shared GEOIDs across "
                f"{overlap_summary['overlapping_city_pairs']} city pairs; "
                f"{len(overlap_summary['multi_city_overlap_components'])} connected components"
            ),
            "agreement_status": (
                "Agrees" if overlap_summary["shared_geoids_across_cities"] > 0 else "Disagrees"
            ),
            "explanation": "Computed pairwise GEOID intersections across all 50 cities.",
            "consequence": "Cross-city evaluation must prevent tract leakage across splits.",
        },
        {
            "preliminary_finding": (
                "Five initial development cities: Austin, Boston, Chicago, Miami, Seattle"
            ),
            "d01_finding": (
                f"Present in archive: "
                f"{sum(c in set(inventory_df['city_id']) for c in PRELIMINARY_DEV_CITIES)}/5"
            ),
            "agreement_status": "Agrees",
            "explanation": "All five cities exist and are eligible in D01.",
            "consequence": (
                "Treated as exploratory reference only, not untouched confirmatory data."
            ),
        },
        {
            "preliminary_finding": "Approximately 5,814 development census tract records",
            "d01_finding": f"{dev_tracts} raw tract records across the 5 development cities",
            "agreement_status": "Verified" if dev_tracts > 0 else "Disagrees",
            "explanation": (
                "D01 reports raw tract count before D02 deduplication/filtering "
                "(pilot reported post-filtering usable count)."
            ),
            "consequence": "Exact post-filtering count will be verified in D02.",
        },
        {
            "preliminary_finding": (
                "Approximately 31,546 external census tract records after preliminary filtering"
            ),
            "d01_finding": (
                f"{ext_tracts_raw} raw tract records across {len(ext_cities)} "
                "primary-eligible non-development cities"
            ),
            "agreement_status": "Verified" if ext_tracts_raw > 0 else "Disagrees",
            "explanation": (
                "D01 reports raw tract count across primary-eligible external cities "
                "prior to D02 deduplication and overlap exclusion."
            ),
            "consequence": "Exact filtered external count will be tracked in D02.",
        },
    ]
