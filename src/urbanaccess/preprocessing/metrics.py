"""Frozen accessibility metric loading and human-readable metadata."""

import json
from pathlib import Path
from typing import Any


def load_frozen_metric_mapping(mapping_json_path: Path) -> dict[str, Any]:
    """Load the D01 frozen metric mapping and verify 60 Contour POI fields."""
    if not mapping_json_path.is_file():
        raise FileNotFoundError(f"D01 metric mapping not found: {mapping_json_path}")
    mapping = json.loads(mapping_json_path.read_text(encoding="utf-8"))
    if mapping.get("selected_measure_family") != "Contour":
        raise ValueError(
            f"Expected Contour measure family, got {mapping.get('selected_measure_family')}"
        )
    if mapping.get("verified_count") != 60 or len(mapping.get("fields", [])) != 60:
        raise ValueError("Expected exactly 60 verified Contour POI fields.")
    return mapping


def get_scenario_field_map(mapping: dict[str, Any]) -> dict[tuple[str, int, str], str]:
    """Map (mode, travel_time_minutes, category) -> exact column name."""
    lookup: dict[tuple[str, int, str], str] = {}
    for item in mapping["mappings"]:
        key = (str(item["mode"]), int(item["thresh_minutes"]), str(item["category"]))
        lookup[key] = str(item["field"])
    return lookup
