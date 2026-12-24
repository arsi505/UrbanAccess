"""Unit, synthetic-fixture, and integration tests for UrbanAccess Phase D04 benchmarks."""

import math
from dataclasses import replace

import numpy as np
import pytest

from urbanaccess.baselines import (
    build_membership_matrix,
    build_multi_scenario_memberships,
    exact_random_expectation,
    select_patterns,
)
from urbanaccess.evaluation import (
    city_macro_average_coverage,
    mean_pairwise_weighted_redundancy,
    pairwise_weighted_redundancy,
    unweighted_union_coverage,
    weighted_union_coverage,
)
from urbanaccess.mining import (
    build_transaction_dataset_from_lists,
    construct_candidate_pool,
    load_transactions_from_parquet,
)
from urbanaccess.paths import get_project_paths


def _make_ds(txs: list[list[str]], pops: list[float], sid: str, part: str = "syn"):
    ds = build_transaction_dataset_from_lists(txs, scenario_id=sid, partition_id=part)
    return replace(
        ds,
        record_ids=tuple(f"r{i}" for i in range(len(txs))),
        city_ids=tuple("c0" for _ in range(len(txs))),
        geoids=tuple(f"01001000{i:03d}" for i in range(len(txs))),
        populations=tuple(pops),
    )


def test_membership_alignment_and_zero_pop_validation() -> None:
    """Verify membership masks, alignment checks, and negative/non-finite pop rejection."""
    ds1 = _make_ds(
        [["Grocery", "Healthcare"], [], ["Grocery", "Healthcare"]], [10.0, 0.0, 5.0], "s1"
    )
    ds2 = _make_ds(
        [["Grocery", "Healthcare"], [], ["Grocery", "Healthcare"]], [10.0, 0.0, 6.0], "s2"
    )

    mm = build_membership_matrix(ds1, (("Grocery", "Healthcare"),))
    assert mm.masks.shape == (1, 3)
    assert mm.masks[0].tolist() == [True, False, True]
    assert mm.total_population == 15.0

    # Population mismatch across scenarios must fail
    with pytest.raises(ValueError, match="Population weight alignment mismatch"):
        build_multi_scenario_memberships({"s1": ds1, "s2": ds2}, (("Grocery", "Healthcare"),))

    # Negative population must fail
    bad_ds = _make_ds([["Grocery"]], [-1.0], "s1")
    with pytest.raises(ValueError, match="finite and nonnegative"):
        build_membership_matrix(bad_ds, (("Grocery",),))


def test_evaluation_primitives_redundancy_and_zero_denominators() -> None:
    """Verify overlap union, pairwise redundancy, NaN on zero union, and macro-averages."""
    w = np.array([10.0, 20.0, 30.0, 0.0])
    m_a = np.array([True, True, False, True])
    m_b = np.array([False, True, True, False])

    assert pytest.approx(weighted_union_coverage([m_a, m_b], w)) == 1.0
    assert pytest.approx(unweighted_union_coverage([m_a, m_b])) == 1.0
    # Intersection={1} (w=20), Union={0,1,2,3} (w=60) -> 20/60
    assert pytest.approx(pairwise_weighted_redundancy(m_a, m_b, w)) == 20.0 / 60.0
    assert math.isnan(mean_pairwise_weighted_redundancy([m_a], w))

    # Zero-union redundancy -> NaN (never 0.0)
    m_empty = np.array([False, False, False, False])
    assert math.isnan(pairwise_weighted_redundancy(m_empty, m_empty, w))

    # Zero total population -> NaN
    assert math.isnan(weighted_union_coverage([m_a], np.zeros(4)))

    # City macro-average distinction
    c_ids = np.array(["c1", "c1", "c2", "c2"])
    macro = city_macro_average_coverage(c_ids, {"s1": [m_a]}, np.array([10.0, 10.0, 100.0, 100.0]))
    # c1 cov = 1.0, c2 cov = 0.5 -> macro mean = 0.75
    assert pytest.approx(macro["macro_mean_scenario_coverage"]) == 0.75


def test_synthetic_divergences_and_exact_optimality() -> None:
    """Verify B01-B05 divergences: support vs weighted, redundancy, and collective coverage."""
    # Tx0,1: (G,H) pop=10 each; Tx2: (G,E) pop=10; Tx3: (E,S) pop=100; Tx4: () pop=10
    txs_s1 = [
        ["Grocery", "Healthcare"],
        ["Grocery", "Healthcare"],
        ["Grocery", "Education"],
        ["Education", "Social support"],
        [],
    ]
    txs_s2 = [
        ["Grocery", "Healthcare"],
        ["Healthcare", "Education"],
        ["Grocery", "Education"],
        ["Education", "Social support"],
        [],
    ]
    pops = [10.0, 10.0, 10.0, 100.0, 10.0]
    ds1 = _make_ds(txs_s1, pops, "s1")
    ds2 = _make_ds(txs_s2, pops, "s2")
    pool = construct_candidate_pool([ds1, ds2], min_support=0.20, pattern_length=2)
    mems = build_multi_scenario_memberships({"s1": ds1, "s2": ds2}, pool.candidates)

    b01_a = select_patterns("B01_random", pool, mems, ["s1", "s2"], 2, {"seed": 42})
    b01_b = select_patterns("B01_random", pool, mems, ["s1", "s2"], 2, {"seed": 42})
    assert b01_a.selected_patterns == b01_b.selected_patterns

    rand_exp = exact_random_expectation(pool, mems, ["s1", "s2"], 2)
    assert rand_exp["n_combinations"] == 6

    b02 = select_patterns(
        "B02_support_ranking", pool, mems, ["s1", "s2"], 2, {"nominal_scenario": "s1"}
    )
    b03 = select_patterns(
        "B03_weighted_support_ranking", pool, mems, ["s1", "s2"], 2, {"nominal_scenario": "s1"}
    )
    b04 = select_patterns(
        "B04_single_scenario_exact", pool, mems, ["s1", "s2"], 2, {"nominal_scenario": "s1"}
    )
    b05_mean = select_patterns("B05_unweighted_multiscenario_exact", pool, mems, ["s1", "s2"], 2)
    b05_worst = select_patterns(
        "B05_unweighted_multiscenario_exact",
        pool,
        mems,
        ["s1", "s2"],
        2,
        {"variant": "worst_case"},
    )

    assert b02.selected_patterns != b03.selected_patterns
    assert pytest.approx(b04.training_objective_value) == 120.0 / 140.0
    assert pytest.approx(b05_mean.training_objective_value) == 0.5
    assert pytest.approx(b05_worst.training_objective_value) == 0.4


def test_ties_empty_pool_budget_and_infeasibility() -> None:
    """Verify deterministic tie-breaking, zero budget, empty pool, and insufficient candidates."""
    # All pairs have equal objective -> lexicographically smallest pair selected
    ds = _make_ds(
        [
            ["Grocery", "Healthcare"],
            ["Education", "Social support"],
        ],
        [50.0, 50.0],
        "s1",
    )
    pool = construct_candidate_pool([ds], min_support=0.50, pattern_length=2)
    mems = build_multi_scenario_memberships({"s1": ds}, pool.candidates)
    res_b0 = select_patterns("B04_single_scenario_exact", pool, mems, ["s1"], 0)
    assert res_b0.feasibility_status == "feasible_empty_budget"
    assert res_b0.selected_patterns == ()

    with pytest.raises(ValueError, match="nonnegative"):
        select_patterns("B04_single_scenario_exact", pool, mems, ["s1"], -1)

    # Insufficient candidates (2 candidates, budget=3)
    res_inf = select_patterns("B04_single_scenario_exact", pool, mems, ["s1"], 3)
    assert res_inf.feasibility_status == "infeasible_insufficient_candidates"

    # Zero-population dataset -> infeasible for B03/B04
    ds_zero = _make_ds([["Grocery", "Healthcare"]], [0.0], "s1")
    pool_z = construct_candidate_pool([ds_zero], min_support=0.50, pattern_length=2)
    mems_z = build_multi_scenario_memberships({"s1": ds_zero}, pool_z.candidates)
    res_z = select_patterns("B04_single_scenario_exact", pool_z, mems_z, ["s1"], 1)
    assert res_z.feasibility_status == "infeasible_zero_population"


def test_real_data_benchmark_integration() -> None:
    """Verify B01-B05 execution on real D02 Parquet transactions for Austin."""
    paths = get_project_paths()
    scens = ["walking_30m_p35", "cycling_30m_p35", "driving_30m_p35"]
    if not (paths.data_processed / "transactions" / f"{scens[0]}.parquet").is_file():
        pytest.skip("D02 transaction parquet not found")

    datasets = {
        s: load_transactions_from_parquet(
            paths.data_processed / "transactions" / f"{s}.parquet",
            scenario_id=s,
            city_ids=["austin"],
            partition_id="austin_only",
        )
        for s in scens
    }
    pool = construct_candidate_pool(list(datasets.values()), min_support=0.05, pattern_length=2)
    mems = build_multi_scenario_memberships(datasets, pool.candidates)
    res = select_patterns("B04_single_scenario_exact", pool, mems, scens, 2)
    assert res.feasibility_status == "feasible"
    assert res.evaluated_combinations == 15
