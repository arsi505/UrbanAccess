"""Per-city census tract data quality, duplicate, consistency, and tie-boundary audits."""

import re
from typing import Any

import numpy as np
import pandas as pd

AUDIT_PERCENTILES = [0, 5, 20, 25, 30, 35, 40, 50, 75, 95, 100]
FEASIBILITY_PERCENTILES = [20, 25, 30, 35, 40]
TRACT_GEOID_RE = re.compile(r"^\d{11}$")


def audit_geoid_integrity(tracts: pd.DataFrame) -> dict[str, int]:
    """Audit census tract geographical identifiers (expects 11-digit strings)."""
    geoids = tracts["geoid"]
    missing = int((geoids.isna() | (geoids.astype(str).str.strip() == "")).sum())
    non_missing = geoids.dropna().astype(str).str.strip()
    malformed = int((~non_missing.str.fullmatch(TRACT_GEOID_RE)).sum())
    lengths = non_missing.str.len()
    length_inconsistent = int((lengths != 11).sum())
    duplicate_ids = int(non_missing.duplicated().sum())
    return {
        "tract_records": int(len(tracts)),
        "missing_geoid": missing,
        "malformed_geoid": malformed,
        "length_inconsistent_geoid": length_inconsistent,
        "duplicate_geoid_count": duplicate_ids,
    }


def audit_population_integrity(city_id: str, tracts: pd.DataFrame) -> dict[str, Any]:
    """Audit census tract population values without modifying or imputing records."""
    geoid_info = audit_geoid_integrity(tracts)
    raw_pop = tracts["popu"]
    missing_mask = raw_pop.isna() | (raw_pop.astype(str).str.strip() == "")
    parsed = pd.to_numeric(raw_pop, errors="coerce")
    non_numeric = int((~missing_mask & parsed.isna()).sum())
    non_finite = int(np.isinf(parsed.dropna()).sum())

    finite_vals = parsed[np.isfinite(parsed)]
    negative = int((finite_vals < 0).sum())
    zero_pop = int((finite_vals == 0).sum())
    non_integral = int((finite_vals % 1 != 0).sum())

    return {
        "city_id": city_id,
        **geoid_info,
        "missing_population": int(missing_mask.sum()),
        "non_numeric_population": non_numeric,
        "non_finite_population": non_finite,
        "negative_population": negative,
        "zero_population_tracts": zero_pop,
        "non_integral_population": non_integral,
        "total_population": float(finite_vals.sum()) if len(finite_vals) else 0.0,
        "min_population": float(finite_vals.min()) if len(finite_vals) else np.nan,
        "median_population": float(finite_vals.median()) if len(finite_vals) else np.nan,
        "max_population": float(finite_vals.max()) if len(finite_vals) else np.nan,
    }


def audit_accessibility_statistics(
    city_id: str,
    tracts: pd.DataFrame,
    required_fields: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute accessibility value distributions and missingness per required metric."""
    stats_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    total_tracts = int(len(tracts))

    for field in required_fields:
        if field not in tracts.columns:
            missing_rows.append(
                {
                    "city_id": city_id,
                    "field": field,
                    "total_tracts": total_tracts,
                    "missing_count": total_tracts,
                    "missing_pct": 100.0 if total_tracts > 0 else 0.0,
                    "column_present": False,
                }
            )
            continue

        raw_col = tracts[field]
        raw_missing = raw_col.isna() | (raw_col.astype(str).str.strip() == "")
        parsed = pd.to_numeric(raw_col, errors="coerce")
        inf_count = int(np.isinf(parsed.dropna()).sum())
        valid = parsed[np.isfinite(parsed)]
        valid_count = int(len(valid))
        missing_count = total_tracts - valid_count
        missing_pct = (missing_count / total_tracts * 100.0) if total_tracts > 0 else 0.0

        missing_rows.append(
            {
                "city_id": city_id,
                "field": field,
                "total_tracts": total_tracts,
                "missing_count": int(missing_count),
                "missing_pct": round(missing_pct, 4),
                "column_present": True,
            }
        )

        if valid_count > 0:
            arr = valid.to_numpy(dtype=float)
            q_vals = np.percentile(arr, AUDIT_PERCENTILES)
            q_map = {f"p{p}": float(val) for p, val in zip(AUDIT_PERCENTILES, q_vals)}
            row: dict[str, Any] = {
                "city_id": city_id,
                "field": field,
                "valid_count": valid_count,
                "missing_count": int(raw_missing.sum()),
                "missing_pct": round(missing_pct, 4),
                "zero_count": int((arr == 0).sum()),
                "negative_count": int((arr < 0).sum()),
                "infinite_count": inf_count,
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "mean": float(np.mean(arr)),
                "median": float(np.median(arr)),
                "std": float(np.std(arr, ddof=0)),
                "distinct_values": int(valid.nunique()),
                **q_map,
            }
        else:
            q_map = {f"p{p}": np.nan for p in AUDIT_PERCENTILES}
            row = {
                "city_id": city_id,
                "field": field,
                "valid_count": 0,
                "missing_count": int(raw_missing.sum()),
                "missing_pct": round(missing_pct, 4),
                "zero_count": 0,
                "negative_count": 0,
                "infinite_count": inf_count,
                "min": np.nan,
                "max": np.nan,
                "mean": np.nan,
                "median": np.nan,
                "std": np.nan,
                "distinct_values": 0,
                **q_map,
            }
        stats_rows.append(row)

    return stats_rows, missing_rows


def audit_threshold_consistency(
    city_id: str,
    tracts: pd.DataFrame,
    mapping_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Verify non-decreasing cumulative accessibility across increasing travel-time thresholds."""
    grouped: dict[tuple[str, str], dict[int, str]] = {}
    for item in mapping_rows:
        if item["measure_semantics"] != "cumulative_opportunity":
            continue
        key = (item["category"], item["mode"])
        grouped.setdefault(key, {})[int(item["thresh_minutes"])] = item["field"]

    results: list[dict[str, Any]] = []
    for (category, mode), thresh_map in sorted(grouped.items()):
        sorted_times = sorted(thresh_map.keys())
        for t_low, t_high in zip(sorted_times[:-1], sorted_times[1:]):
            f_low = thresh_map[t_low]
            f_high = thresh_map[t_high]
            if f_low not in tracts.columns or f_high not in tracts.columns:
                continue
            v_low = pd.to_numeric(tracts[f_low], errors="coerce")
            v_high = pd.to_numeric(tracts[f_high], errors="coerce")
            both_valid = np.isfinite(v_low) & np.isfinite(v_high)
            tested = int(both_valid.sum())
            violations_mask = both_valid & (v_low > v_high + 1e-9)
            violation_count = int(violations_mask.sum())
            example_geoid = ""
            if violation_count > 0:
                example_geoid = str(tracts.loc[violations_mask, "geoid"].iloc[0])
            results.append(
                {
                    "city_id": city_id,
                    "category": category,
                    "mode": mode,
                    "t_low": t_low,
                    "t_high": t_high,
                    "tested_records": tested,
                    "violation_count": violation_count,
                    "example_geoid": example_geoid,
                }
            )
    return results


def audit_percentile_ties(
    city_id: str,
    tracts: pd.DataFrame,
    mapping_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Assess tie density at proposed deficiency percentile boundaries."""
    rows: list[dict[str, Any]] = []
    for item in mapping_rows:
        field = item["field"]
        if field not in tracts.columns:
            continue
        vals = pd.to_numeric(tracts[field], errors="coerce")
        valid = vals[np.isfinite(vals)].to_numpy(dtype=float)
        n_valid = len(valid)
        if n_valid == 0:
            continue
        for pct in FEASIBILITY_PERCENTILES:
            thresh = float(np.percentile(valid, pct))
            tied_count = int((valid == thresh).sum())
            strictly_below = int((valid < thresh).sum())
            at_or_below = int((valid <= thresh).sum())
            rows.append(
                {
                    "city_id": city_id,
                    "field": field,
                    "category": item["category"],
                    "mode": item["mode"],
                    "thresh_minutes": item["thresh_minutes"],
                    "target_percentile": pct,
                    "valid_count": n_valid,
                    "threshold_value": thresh,
                    "is_zero_threshold": thresh == 0.0,
                    "tied_count": tied_count,
                    "pct_strictly_below": round(strictly_below / n_valid * 100.0, 4),
                    "pct_at_or_below": round(at_or_below / n_valid * 100.0, 4),
                    "exceeds_target_by_pct": round((at_or_below / n_valid * 100.0) - pct, 4),
                }
            )
    return rows


def audit_city_duplicates_and_conflicts(
    city_id: str,
    tracts: pd.DataFrame,
    selected_fields: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Distinguish exact full-row duplicates, selected-field duplicates, and conflicting GEOIDs."""
    present_selected = [c for c in ["geoid", "popu", *selected_fields] if c in tracts.columns]
    exact_full_dups = int(tracts.duplicated(keep="first").sum())
    exact_selected_dups = int(tracts.duplicated(subset=present_selected, keep="first").sum())

    # Deduplicate exact selected rows first to isolate repeated GEOIDs with identical vs conflicting
    dedup_selected = tracts.drop_duplicates(subset=present_selected, keep="first")
    geoid_counts = tracts["geoid"].value_counts()
    repeated_geoids = geoid_counts[geoid_counts > 1].index.tolist()

    conflict_geoids_mask = dedup_selected["geoid"].duplicated(keep=False)
    conflicting_df = dedup_selected[conflict_geoids_mask]
    conflicting_geoids = sorted(conflicting_df["geoid"].dropna().astype(str).unique().tolist())

    identical_repeated_geoids = len(
        [g for g in repeated_geoids if str(g) not in set(conflicting_geoids)]
    )

    dup_summary = {
        "city_id": city_id,
        "total_tract_rows": int(len(tracts)),
        "exact_full_duplicate_rows": exact_full_dups,
        "exact_selected_duplicate_rows": exact_selected_dups,
        "repeated_geoid_identical_values_count": identical_repeated_geoids,
        "conflicting_geoid_count": len(conflicting_geoids),
        "conflicting_row_count": int(len(conflicting_df)),
        "example_conflicting_geoid": conflicting_geoids[0] if conflicting_geoids else "",
    }

    conflict_rows: list[dict[str, Any]] = []
    # Cap representative examples per city for compact audit CSV
    for gid in conflicting_geoids[:20]:
        sub = conflicting_df[conflicting_df["geoid"] == gid]
        conflict_rows.append(
            {
                "city_id": city_id,
                "geoid": str(gid),
                "conflicting_row_count": int(len(sub)),
                "distinct_popu_values": "|".join(str(x) for x in sub["popu"].unique()),
            }
        )

    return dup_summary, conflict_rows
