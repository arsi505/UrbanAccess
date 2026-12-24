"""Unit and integration tests for UrbanAccess Phase D02 preprocessing and scenarios."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from urbanaccess.config import load_all_configs
from urbanaccess.paths import get_project_paths
from urbanaccess.preprocessing import (
    build_city_scenario_transactions,
    clean_city_tracts,
    compute_city_scenario_thresholds,
    compute_dataframe_content_hash,
    deduplicate_city_tracts,
    get_scenario_field_map,
    load_eligible_city_cohort,
    load_frozen_metric_mapping,
    validate_processed_tracts,
    validate_transactions_df,
)
from urbanaccess.scenarios import (
    CANONICAL_ITEM_NAMES,
    DEFICIT_COLUMNS,
    ScenarioSpec,
    build_core_scenario_catalog,
    build_geographical_groups,
    build_grouped_cv_folds,
    build_historical_partition,
    catalog_to_dataframe,
    load_scenario_transactions_parquet,
    make_scenario_id,
    save_scenario_transactions_parquet,
    validate_partitions_no_leakage,
)


def test_scenario_id_and_catalog_uniqueness() -> None:
    """Verify deterministic scenario IDs and 75-item core catalog uniqueness."""
    assert make_scenario_id("walking", 30, 35) == "walking_30m_p35"
    assert (
        make_scenario_id("walking", 30, 35, comparison_policy="strict_lt")
        == "walking_30m_p35__strict_lt"
    )
    configs = load_all_configs()
    core = build_core_scenario_catalog(configs["data"])
    assert len(core) == 75
    df = catalog_to_dataframe(core)
    assert df["scenario_id"].is_unique
    assert int((df["tier"] == "primary").sum()) == 3


def test_canonical_item_ordering_and_metric_mapping() -> None:
    """Verify canonical item ordering and 60-field D01 metric mapping."""
    assert CANONICAL_ITEM_NAMES == ("Grocery", "Healthcare", "Education", "Social support")
    assert DEFICIT_COLUMNS == (
        "grocery_deficit",
        "healthcare_deficit",
        "education_deficit",
        "social_support_deficit",
    )
    paths = get_project_paths()
    mapping = load_frozen_metric_mapping(paths.data_manifests / "metric_mapping.json")
    fmap = get_scenario_field_map(mapping)
    assert len(fmap) == 60
    assert fmap[("walking", 30, "grocery")] == "Co_poiGro_Wa_30"


def test_eligibility_filtering_and_tract_cleaning() -> None:
    """Verify Louisville exclusion, Tract-only selection, GEOID preservation, and missing drop."""
    paths = get_project_paths()
    eligible, excluded = load_eligible_city_cohort(
        paths.data_manifests / "eligibility_manifest.csv"
    )
    assert "louisville" not in eligible
    assert any(e["city_id"] == "louisville" for e in excluded)

    raw = pd.DataFrame(
        {
            "geoid": ["01001", "01001000100", "01001000200", "01001000300"],
            "level": ["County", "Tract", "Tract", "Tract"],
            "popu": ["500", "100", "0", "200"],
            "lat": ["32.0", "32.1", "32.2", "32.3"],
            "lon": ["-86.0", "-86.1", "-86.2", "-86.3"],
            "m1": ["10", "5", "7", ""],
        }
    )
    cleaned, d_log, ex_rows, c_sum = clean_city_tracts("demo", raw, ["m1"], "test")
    assert len(cleaned) == 2
    assert list(cleaned["geoid"]) == ["01001000100", "01001000200"]
    assert cleaned["popu"].tolist() == [100.0, 0.0]
    assert len(ex_rows) == 1
    assert "missing_or_nonfinite_accessibility" in ex_rows[0]["exclusion_reason"]
    assert c_sum["zero_population_tracts"] == 1


def test_deduplication_and_conflict_quarantine() -> None:
    """Verify exact duplicate removal and quarantine of conflicting GEOIDs."""
    tracts = pd.DataFrame(
        {
            "geoid": ["01001000100", "01001000100", "01001000200", "01001000200"],
            "level": ["Tract", "Tract", "Tract", "Tract"],
            "popu": ["100", "100", "200", "250"],
            "lat": ["1.0", "1.0", "2.0", "2.0"],
            "lon": ["1.0", "1.0", "2.0", "2.0"],
            "m1": ["5", "5", "6", "6"],
        }
    )
    cleaned, d_log, quarantined = deduplicate_city_tracts("demo", tracts, ["m1"])
    assert len(cleaned) == 1
    assert cleaned["geoid"].iloc[0] == "01001000100"
    assert len(d_log) == 1
    assert len(quarantined) == 2


def test_thresholds_ties_constant_and_empty_transactions(tmp_path: Path) -> None:
    """Verify linear quantile, inclusive vs strict, zero thresholds, constant col, and empty tx."""
    city_df = pd.DataFrame(
        {
            "record_id": ["c::01001000100", "c::01001000200", "c::01001000300", "c::01001000400"],
            "city_id": ["c", "c", "c", "c"],
            "geoid": ["01001000100", "01001000200", "01001000300", "01001000400"],
            "level": ["Tract", "Tract", "Tract", "Tract"],
            "popu": [0.0, 100.0, 200.0, 300.0],
            "lat": [1.0, 1.0, 1.0, 1.0],
            "lon": [1.0, 1.0, 1.0, 1.0],
            "geo_group_id": ["g0", "g0", "g0", "g0"],
            "source_provenance": ["t", "t", "t", "t"],
            "gro": [0.0, 0.0, 5.0, 10.0],
            "med": [1.0, 1.0, 1.0, 1.0],  # constant metric
            "edu": [10.0, 20.0, 30.0, 40.0],
            "soc": [10.0, 20.0, 30.0, 40.0],
        }
    )
    validate_processed_tracts(city_df, ["gro", "med", "edu", "soc"])
    fmap = {
        ("walking", 30, "grocery"): "gro",
        ("walking", 30, "healthcare"): "med",
        ("walking", 30, "education"): "edu",
        ("walking", 30, "social_support"): "soc",
    }

    spec_inc = ScenarioSpec(
        "walking_30m_p25", "walking", 30, 25, "inclusive_le", "retain_zero_pop", "sensitivity"
    )
    thresh_inc, _, ties_inc = compute_city_scenario_thresholds(city_df, spec_inc, fmap)
    assert thresh_inc["grocery"] == 0.0
    assert ties_inc[0]["is_zero_threshold"] is True
    assert ties_inc[1]["is_constant_metric"] is True
    assert ties_inc[1]["all_deficient"] is True

    tx_inc, _ = build_city_scenario_transactions(city_df, spec_inc, thresh_inc, fmap)
    validate_transactions_df(tx_inc)
    assert len(tx_inc) == 4
    assert tx_inc["popu"].sum() == 600.0

    # Strict < on zero threshold classifies 0 records as deficient; empty tx retained
    spec_str = ScenarioSpec(
        "walking_30m_p25__strict_lt",
        "walking",
        30,
        25,
        "strict_lt",
        "exclude_zero_pop",
        "sensitivity",
    )
    thresh_str, _, ties_str = compute_city_scenario_thresholds(city_df, spec_str, fmap)
    assert ties_str[1]["none_deficient"] is True
    tx_str, summary_str = build_city_scenario_transactions(city_df, spec_str, thresh_str, fmap)
    validate_transactions_df(tx_str)
    assert len(tx_str) == 3  # zero-pop tract excluded
    assert summary_str["len_0_count"] == 2  # 2 tracts have empty transactions, 1 has edu+soc

    # Parquet round-trip and content hash determinism
    pq_path = save_scenario_transactions_parquet(tx_inc, tmp_path, spec_inc.scenario_id)
    loaded = load_scenario_transactions_parquet(tmp_path, spec_inc.scenario_id)
    assert compute_dataframe_content_hash(tx_inc) == compute_dataframe_content_hash(loaded)
    assert pq_path.is_file()


def test_geographical_groups_and_leakage_detection() -> None:
    """Verify connected components, grouped CV folds, and GEOID leakage detection."""
    city_geoids = {
        "a": {"01", "02"},
        "b": {"02", "03"},
        "c": {"04", "05"},
    }
    groups, c2g = build_geographical_groups(["a", "b", "c"], city_geoids)
    assert len(groups) == 2
    assert c2g["a"] == c2g["b"]
    assert c2g["c"] != c2g["a"]

    hist = build_historical_partition(["a", "b", "c"], ["c"], c2g)
    folds = build_grouped_cv_folds(groups)
    val = validate_partitions_no_leakage(hist, folds, city_geoids)
    assert all(r["leakage_free"] for r in val)

    # Corrupt partition must raise AssertionError on leakage
    bad_hist = dict(hist, development_cities=["a"], evaluation_cities=["b"])
    with pytest.raises(AssertionError, match="leakage"):
        validate_partitions_no_leakage(bad_hist, folds, city_geoids)


def test_d02_processed_outputs_integration() -> None:
    """Verify D02 processed Parquet, manifests, and content invariants if generated."""
    paths = get_project_paths()
    pq_path = paths.data_processed / "accessibility_tracts.parquet"
    if not pq_path.is_file():
        pytest.skip("D02 processed parquet not yet generated")

    df = pd.read_parquet(pq_path, engine="pyarrow")
    mapping = load_frozen_metric_mapping(paths.data_manifests / "metric_mapping.json")
    validate_processed_tracts(df, mapping["fields"])
    assert df["city_id"].nunique() == 49
    assert np.isfinite(df[mapping["fields"]].to_numpy()).all()
