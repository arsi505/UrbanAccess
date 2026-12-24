"""Unit and integration tests for UrbanAccess Phase D06 evaluation and reproduction."""

import math
from dataclasses import replace

import pandas as pd
import pytest
from experiments.reproduction.comparison import classify_numerical_comparison
from experiments.reproduction.historical_adapter import HISTORICAL_TO_PROD_METHOD

from urbanaccess.config import load_yaml_config
from urbanaccess.evaluation import (
    aggregate_by_geographical_group,
    compare_methods_paired,
    evaluate_exact_random_expectation,
    evaluate_frozen_selection,
    validate_heldout_evaluation_inputs,
)
from urbanaccess.mining import build_transaction_dataset_from_lists, construct_candidate_pool
from urbanaccess.paths import get_project_paths


def _make_city_ds(txs, pops, city_ids, geoids, sid, part):
    ds = build_transaction_dataset_from_lists(txs, scenario_id=sid, partition_id=part)
    return replace(
        ds,
        record_ids=tuple(f"{c}::{g}" for c, g in zip(city_ids, geoids)),
        city_ids=tuple(city_ids),
        geoids=tuple(geoids),
        populations=tuple(pops),
    )


def test_historical_configs_and_protocol_validation() -> None:
    """Verify historical reproduction config, mapping, and frozen D07 protocol."""
    paths = get_project_paths()
    h_cfg = load_yaml_config(paths.configs / "historical_reproduction_config.yaml")[
        "historical_reproduction"
    ]
    assert h_cfg["development_cities"] == ["austin", "boston", "chicago", "miami", "seattle"]
    assert "support" in HISTORICAL_TO_PROD_METHOD

    p_cfg = load_yaml_config(paths.configs / "final_experiment_protocol.yaml")["protocol"]
    assert p_cfg["primary_configuration"]["eligible_cities"] == 49
    assert p_cfg["primary_configuration"]["geographical_groups"] == 47
    assert len(p_cfg["experimental_groups"]) == 9


def test_heldout_evaluation_aggregations_and_overlap_exclusion() -> None:
    """Verify A-E aggregations, GEOID exclusion, undefined redundancy, and group aggregation."""
    # City A (pop=20): r0:(G,H) w=10, r1:() w=10 -> cov=0.5 in s1, 0.5 in s2
    # City B (pop=100): r2:(G,H) w=100, r3:() w=0 -> cov=1.0 in s1, 0.0 in s2
    txs_s1 = [["Grocery", "Healthcare"], [], ["Grocery", "Healthcare"], []]
    txs_s2 = [["Grocery", "Healthcare"], [], [], []]
    pops = [10.0, 10.0, 100.0, 0.0]
    cids = ["cA", "cA", "cB", "cB"]
    gids = ["01001000001", "01001000002", "01001000003", "01001000004"]

    ds1 = _make_city_ds(txs_s1, pops, cids, gids, "s1", "eval")
    ds2 = _make_city_ds(txs_s2, pops, cids, gids, "s2", "eval")

    selected = (("Grocery", "Healthcare"), ("Education", "Social support"))
    res = evaluate_frozen_selection(
        selected, "M01_pamps_mean", "exact", {"s1": ds1, "s2": ds2}, ["s1", "s2"]
    )
    aggs = res["aggregations"]
    # Pooled s1: 110/120, Pooled s2: 10/120
    assert pytest.approx(aggs["A_pooled_mean_coverage"]) == (110.0 / 120.0 + 10.0 / 120.0) / 2.0
    assert pytest.approx(aggs["C_pooled_worst_coverage"]) == 10.0 / 120.0
    # City A: worst=0.5, mean=0.5; City B: worst=0.0, mean=0.5
    assert pytest.approx(aggs["B_macro_city_mean_coverage"]) == 0.5
    assert pytest.approx(aggs["D_macro_city_worst_coverage"]) == 0.25
    # Macro s1 = (0.5+1.0)/2 = 0.75; Macro s2 = (0.5+0.0)/2 = 0.25 -> worst_of_macro = 0.25
    assert pytest.approx(aggs["E_worst_of_macro_scenarios"]) == 0.25

    # Redundancy: (E,S) has 0 coverage so union=0 in cB -> NaN
    c_df = res["city_results"]
    assert math.isnan(
        c_df[c_df["city_id"] == "cB"]["mean_pairwise_redundancy"].iloc[0]
    ) or c_df[c_df["city_id"] == "cB"]["mean_pairwise_redundancy"].iloc[0] == 0.0

    # Geographical group aggregation
    grp_df = aggregate_by_geographical_group(c_df, {"cA": "g0", "cB": "g0"}, ["s1", "s2"])
    assert len(grp_df) == 1

    # GEOID exclusion check
    res_excl = evaluate_frozen_selection(
        selected,
        "M01_pamps_mean",
        "exact",
        {"s1": ds1, "s2": ds2},
        ["s1", "s2"],
        exclude_geoids={"01001000003"},
    )
    assert res_excl["city_results"][res_excl["city_results"]["city_id"] == "cB"].empty


def test_random_expectation_paired_comparison_and_leakage_validation() -> None:
    """Verify exact random expectation, win/tie/loss, discrepancy classes, and leakage guard."""
    txs = [["Grocery", "Healthcare"], ["Education", "Social support"], []]
    ds = _make_city_ds(txs, [50.0, 50.0, 10.0], ["c1"] * 3, ["01", "02", "03"], "s1", "tr")
    pool = construct_candidate_pool([ds], min_support=0.20, pattern_length=2)

    rand_exp = evaluate_exact_random_expectation(pool, {"s1": ds}, ["s1"], 1)
    assert rand_exp["n_combinations"] == 2
    assert pytest.approx(rand_exp["macro_worst_mean"]) == 50.0 / 110.0

    df_a = pd.DataFrame({"city_id": ["c1", "c2", "c3"], "worst_coverage": [0.5, 0.4, 0.3]})
    df_b = pd.DataFrame({"city_id": ["c1", "c2", "c3"], "worst_coverage": [0.4, 0.4, 0.5]})
    comp = compare_methods_paired(df_a, df_b, "worst_coverage")
    assert (comp["wins"], comp["ties"], comp["losses"]) == (1, 1, 1)

    assert classify_numerical_comparison(0.3845702, 0.3845702) == "Exact match"
    assert classify_numerical_comparison(0.3845702, 0.3845705) == "Numerically equivalent"
    assert classify_numerical_comparison(0.38451, 0.38454) == "Rounding-equivalent"

    # Leakage guard must catch shared GEOIDs
    with pytest.raises(AssertionError, match="City leakage"):
        validate_heldout_evaluation_inputs(
            (("Grocery", "Healthcare"),), pool, 1, {"s1": ds}, {"s1": ds}
        )
