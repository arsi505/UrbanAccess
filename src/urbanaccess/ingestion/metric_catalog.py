"""Official accessibility metric dictionary parsing and mapping."""

from pathlib import Path
from typing import Any

import pandas as pd

CATEGORY_TO_KIND = {
    "grocery": "POIs: Groceries",
    "healthcare": "POIs: Medical",
    "education": "POIs: Education",
    "social_support": "POIs: Social Support",
}

MODE_TO_LABEL = {
    "walking": "Walk",
    "cycling": "Bike",
    "driving": "Drive",
}

MEASURE_SEMANTICS = {
    "Contour": "cumulative_opportunity",
    "Gravity": "gravity_based",
    "E2SFCA": "enhanced_two_step_floating_catchment_area",
    "M2SFCA": "modified_two_step_floating_catchment_area",
}


def load_and_audit_metric_catalog(metrics_csv: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse access_metrics.csv and return catalog DataFrame plus audit summary."""
    if not metrics_csv.is_file():
        raise FileNotFoundError(f"Metric dictionary not found: {metrics_csv}")

    df = pd.read_csv(metrics_csv, dtype=str).fillna("")
    expected_cols = ["field", "measure", "kind", "mode", "thresh"]
    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in metric dictionary: {missing_cols}")

    df["thresh_minutes"] = df["thresh"].str.extract(r"(\d+)").astype(int)
    df["measure_semantics"] = df["measure"].map(MEASURE_SEMANTICS).fillna("unknown")

    summary = {
        "total_definitions": int(len(df)),
        "unique_fields": int(df["field"].nunique()),
        "duplicate_fields": int(df["field"].duplicated().sum()),
        "missing_cells": int((df[expected_cols] == "").sum().sum()),
        "columns": list(df.columns),
        "measures": df["measure"].value_counts().to_dict(),
        "kinds": df["kind"].value_counts().to_dict(),
        "modes": df["mode"].value_counts().to_dict(),
        "thresholds": df["thresh"].value_counts().to_dict(),
    }
    return df, summary


def build_required_metric_mapping(
    catalog: pd.DataFrame,
    measure: str = "Contour",
    categories: list[str] | None = None,
    modes: list[str] | None = None,
    thresholds_minutes: list[int] | None = None,
) -> dict[str, Any]:
    """Map required UrbanAccess categories, modes, and thresholds to verified field names."""
    cats = categories or list(CATEGORY_TO_KIND.keys())
    mode_list = modes or list(MODE_TO_LABEL.keys())
    thresh_list = thresholds_minutes or [15, 30, 45, 60, 90]

    mapping_rows: list[dict[str, Any]] = []
    missing_combinations: list[dict[str, Any]] = []

    for cat in cats:
        kind_label = CATEGORY_TO_KIND[cat]
        for mode in mode_list:
            mode_label = MODE_TO_LABEL[mode]
            for thresh in thresh_list:
                subset = catalog[
                    (catalog["measure"] == measure)
                    & (catalog["kind"] == kind_label)
                    & (catalog["mode"] == mode_label)
                    & (catalog["thresh_minutes"] == thresh)
                ]
                if len(subset) == 1:
                    row = subset.iloc[0]
                    mapping_rows.append(
                        {
                            "field": row["field"],
                            "measure": row["measure"],
                            "measure_semantics": row["measure_semantics"],
                            "category": cat,
                            "kind": kind_label,
                            "mode": mode,
                            "mode_label": mode_label,
                            "thresh_minutes": thresh,
                        }
                    )
                else:
                    missing_combinations.append(
                        {
                            "measure": measure,
                            "category": cat,
                            "mode": mode,
                            "thresh_minutes": thresh,
                            "match_count": int(len(subset)),
                        }
                    )

    alternative_families = {}
    for alt_measure in sorted(catalog["measure"].unique()):
        if alt_measure == measure:
            continue
        alt_subset = catalog[
            (catalog["measure"] == alt_measure)
            & (catalog["kind"].isin(CATEGORY_TO_KIND.values()))
        ]
        alternative_families[alt_measure] = {
            "semantics": MEASURE_SEMANTICS.get(alt_measure, "unknown"),
            "matching_poi_metrics": int(len(alt_subset)),
        }

    return {
        "selected_measure_family": measure,
        "selected_measure_semantics": MEASURE_SEMANTICS.get(measure, "unknown"),
        "rationale": (
            "Contour (cumulative-opportunity) measures directly count reachable opportunities "
            "within each travel-time threshold, have monotonic threshold semantics, and align "
            "with the preliminary pilot specification."
        ),
        "expected_count": len(cats) * len(mode_list) * len(thresh_list),
        "verified_count": len(mapping_rows),
        "missing_combinations": missing_combinations,
        "fields": [r["field"] for r in mapping_rows],
        "mappings": mapping_rows,
        "alternative_families": alternative_families,
    }
