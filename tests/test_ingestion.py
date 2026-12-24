"""Unit and integration tests for UrbanAccess D01 ingestion and integrity audit."""

import gzip
import io
import zipfile
from pathlib import Path

import pandas as pd

from urbanaccess.ingestion import (
    audit_accessibility_statistics,
    audit_city_duplicates_and_conflicts,
    audit_city_schema,
    audit_cross_city_overlap,
    audit_geoid_integrity,
    audit_percentile_ties,
    audit_population_integrity,
    audit_threshold_consistency,
    build_required_metric_mapping,
    classify_city_eligibility,
    is_safe_archive_path,
    list_city_members,
    load_and_audit_metric_catalog,
    open_city_csv_stream,
    sha256_bytes,
    sha256_file,
    validate_zip_archive,
)
from urbanaccess.paths import get_project_paths


def test_hashing_and_raw_hashes_unchanged(tmp_path: Path) -> None:
    """Verify SHA-256 helper and confirm raw dataset hashes match D00 inventory."""
    sample = tmp_path / "sample.bin"
    payload = b"urbanaccess-d01"
    sample.write_bytes(payload)
    assert sha256_file(sample) == sha256_bytes(payload)

    paths = get_project_paths()
    assert (
        sha256_file(paths.data_raw / "access.zip")
        == "A63ED1170696AFEA453EE05A86D099D72B314633752AE85F90B4D22084B8542C"
    )
    assert (
        sha256_file(paths.data_raw / "access_metrics.csv")
        == "92129FB81326D9B05E88693187F2E6D27CDBD7FC46157CD31EF32E25EF1FAFC6"
    )


def test_unsafe_archive_path_rejection() -> None:
    """Ensure traversal and absolute paths are rejected."""
    assert is_safe_archive_path("access/austin.csv.gz") is True
    assert is_safe_archive_path("../evil.csv.gz") is False
    assert is_safe_archive_path("access/../../evil.csv.gz") is False
    assert is_safe_archive_path("/etc/passwd") is False
    assert is_safe_archive_path("C:\\evil.csv") is False


def test_archive_integrity_synthetic(tmp_path: Path) -> None:
    """Validate synthetic ZIP archive handling with gzipped CSV member."""
    zpath = tmp_path / "test.zip"
    csv_bytes = b"geoid,level,popu\n01001000100,Tract,100\n"
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        gz.write(csv_bytes)

    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("access/demo.csv.gz", buf.getvalue())

    report = validate_zip_archive(zpath)
    assert report["is_valid"] is True
    assert report["city_member_count"] == 1
    members = list_city_members(zpath)
    assert len(members) == 1
    assert members[0].city_id == "demo"
    with open_city_csv_stream(zpath, members[0].member_name) as stream:
        df = pd.read_csv(stream, dtype=str)
    assert df["geoid"].iloc[0] == "01001000100"


def test_metric_catalog_parsing_and_mapping() -> None:
    """Verify official access_metrics.csv parses 600 metrics and maps 60 Contour POI fields."""
    paths = get_project_paths()
    catalog, summary = load_and_audit_metric_catalog(paths.data_raw / "access_metrics.csv")
    assert summary["total_definitions"] == 600
    assert summary["unique_fields"] == 600
    assert summary["duplicate_fields"] == 0

    mapping = build_required_metric_mapping(catalog, measure="Contour")
    assert mapping["verified_count"] == 60
    assert mapping["expected_count"] == 60
    assert len(mapping["missing_combinations"]) == 0


def test_schema_geoid_missing_nonfinite_and_population_audits() -> None:
    """Verify schema comparison, leading-zero GEOID preservation, missing/inf/popu checks."""
    df = pd.DataFrame(
        {
            "geoid": ["01001020100", "bad_id", "01001020200", "01001020300"],
            "level": ["Tract", "Tract", "Tract", "Tract"],
            "popu": ["100", "-5", "0", "inf"],
            "Co_poiGro_Wa_30": ["1.0", "", "inf", "not_a_number"],
        }
    )
    schema_rec, avail = audit_city_schema(
        "synthetic",
        df,
        list(df.columns),
        {"Co_poiGro_Wa_30"},
        ["Co_poiGro_Wa_30", "Co_poiMed_Wa_30"],
    )
    assert schema_rec["missing_required_count"] == 1
    assert schema_rec["malformed_numeric_cells"] == 1
    assert avail["Co_poiGro_Wa_30"] is True
    assert avail["Co_poiMed_Wa_30"] is False

    geoid_res = audit_geoid_integrity(df)
    assert geoid_res["malformed_geoid"] == 1

    pop_res = audit_population_integrity("synthetic", df)
    assert pop_res["negative_population"] == 1
    assert pop_res["zero_population_tracts"] == 1
    assert pop_res["non_finite_population"] == 1

    acc_stats, miss_rows = audit_accessibility_statistics("synthetic", df, ["Co_poiGro_Wa_30"])
    assert acc_stats[0]["valid_count"] == 1
    assert acc_stats[0]["infinite_count"] == 1
    assert miss_rows[0]["missing_count"] == 3


def test_duplicates_conflicts_and_cross_city_overlap() -> None:
    """Verify exact duplicates, conflicting GEOIDs, and cross-city overlap detection."""
    tracts_a = pd.DataFrame(
        {
            "geoid": ["01001000100", "01001000100", "01001000200", "01001000200"],
            "popu": ["100", "100", "200", "250"],
            "m1": ["1", "1", "2", "2"],
        }
    )
    dup_sum, conf_rows = audit_city_duplicates_and_conflicts("city_a", tracts_a, ["m1"])
    assert dup_sum["exact_selected_duplicate_rows"] == 1
    assert dup_sum["conflicting_geoid_count"] == 1
    assert conf_rows[0]["geoid"] == "01001000200"

    tracts_b = pd.DataFrame(
        {
            "geoid": ["01001000100", "01001000300"],
            "popu": [100.0, 300.0],
        }
    )
    tracts_a_light = pd.DataFrame(
        {
            "geoid": ["01001000100", "01001000200"],
            "popu": [100.0, 200.0],
        }
    )
    overlap_rows, matrix, summary = audit_cross_city_overlap(
        {"city_a": tracts_a_light, "city_b": tracts_b}
    )
    assert summary["shared_geoids_across_cities"] == 1
    assert overlap_rows[0]["shared_geoid_count"] == 1
    assert matrix.loc["city_a", "city_b"] == 1


def test_threshold_consistency_and_percentile_ties() -> None:
    """Verify cumulative threshold violation detection and percentile tie calculation."""
    tracts = pd.DataFrame(
        {
            "geoid": ["01001000100", "01001000200", "01001000300", "01001000400"],
            "Co_poiGro_Wa_15": ["0", "0", "5", "10"],
            "Co_poiGro_Wa_30": ["0", "0", "3", "10"],  # 5 > 3 is a violation
        }
    )
    mappings = [
        {
            "field": "Co_poiGro_Wa_15",
            "category": "grocery",
            "mode": "walking",
            "thresh_minutes": 15,
            "measure_semantics": "cumulative_opportunity",
        },
        {
            "field": "Co_poiGro_Wa_30",
            "category": "grocery",
            "mode": "walking",
            "thresh_minutes": 30,
            "measure_semantics": "cumulative_opportunity",
        },
    ]
    cons = audit_threshold_consistency("demo", tracts, mappings)
    assert len(cons) == 1
    assert cons[0]["violation_count"] == 1
    assert cons[0]["example_geoid"] == "01001000300"

    ties = audit_percentile_ties("demo", tracts, [mappings[0]])
    p20 = [r for r in ties if r["target_percentile"] == 20][0]
    assert p20["is_zero_threshold"] is True
    assert p20["tied_count"] == 2
    assert p20["pct_at_or_below"] == 50.0


def test_eligibility_classification_and_source_integration() -> None:
    """Verify eligibility classification logic and integration with source archive member."""
    mappings = [
        {"field": "f30", "mode": "walking", "thresh_minutes": 30},
        {"field": "f15", "mode": "walking", "thresh_minutes": 15},
    ]
    elig = classify_city_eligibility(
        city_id="demo",
        inventory_row={"tract_count": 10},
        schema_row={"malformed_numeric_cells": 0},
        pop_row={"total_population": 1000.0, "malformed_geoid": 0, "negative_population": 0},
        dup_row={"exact_selected_duplicate_rows": 0, "conflicting_geoid_count": 0},
        availability={"f30": False, "f15": True},
        mapping_rows=mappings,
        overlap_components=[],
    )
    assert elig["overall_status"] == "Ineligible for specified experiments"
    assert elig["eligible_primary_30min"] is False

    # Integration check against one small source archive member (hartford.csv.gz)
    paths = get_project_paths()
    with open_city_csv_stream(paths.data_raw / "access.zip", "access/hartford.csv.gz") as stream:
        hartford_df = pd.read_csv(stream, nrows=20, dtype=str)
    assert "geoid" in hartford_df.columns
    assert "level" in hartford_df.columns
