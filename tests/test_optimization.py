"""Unit, property-based, and integration tests for UrbanAccess Phase D05 PAMPS."""

from dataclasses import replace

import numpy as np
import pytest

from urbanaccess.baselines import build_multi_scenario_memberships, select_patterns
from urbanaccess.mining import (
    build_transaction_dataset_from_lists,
    construct_candidate_pool,
    load_transactions_from_parquet,
)
from urbanaccess.optimization import (
    build_combination_coverage_table,
    build_combination_diagnostics,
    run_independent_pamps_oracle,
    select_pamps_mean,
    select_pamps_worst,
    verify_pamps_mathematical_invariants,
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


def test_pamps_mean_worst_disagreement_and_oracle() -> None:
    """Verify M01 vs M02 disagreement fixture, oracle match, invariants, and diagnostics."""
    txs_s1 = [
        ["Grocery", "Healthcare"],
        ["Grocery", "Education"],
        ["Education", "Social support"],
        ["Healthcare", "Social support"],
    ]
    txs_s2 = [
        ["Grocery", "Healthcare"],
        [],
        ["Education", "Social support"],
        ["Healthcare", "Social support"],
    ]
    pops = [10.0, 90.0, 40.0, 40.0]
    ds1 = _make_ds(txs_s1, pops, "s1")
    ds2 = _make_ds(txs_s2, pops, "s2")
    pool = construct_candidate_pool([ds1, ds2], min_support=0.20, pattern_length=2)
    mems = build_multi_scenario_memberships({"s1": ds1, "s2": ds2}, pool.candidates)
    table = build_combination_coverage_table(pool, mems, ["s1", "s2"], 2)

    m01 = select_pamps_mean(pool, mems, ["s1", "s2"], 2, coverage_table=table)
    m02 = select_pamps_worst(pool, mems, ["s1", "s2"], 2, coverage_table=table)
    oracle = run_independent_pamps_oracle({"s1": ds1, "s2": ds2}, pool, ["s1", "s2"], 2)

    assert m01.selected_patterns != m02.selected_patterns
    assert m01.selected_patterns == oracle["m01_oracle_selected"]
    assert m02.selected_patterns == oracle["m02_oracle_selected"]
    assert pytest.approx(m01.objective_value) == (130.0 / 180.0 + 40.0 / 180.0) / 2.0
    assert pytest.approx(m02.objective_value) == 80.0 / 180.0
    assert m02.worst_case_scenarios == ("s1", "s2")

    inv = verify_pamps_mathematical_invariants(m01, m02, table, mems)
    assert inv["all_invariants_passed"] is True

    diag = build_combination_diagnostics(table, mems, m01, m02, nominal_scenario="s1")
    assert len(diag) == 6
    assert sum(d["is_selected_m01"] for d in diag) == 1
    assert sum(d["is_selected_m02"] for d in diag) == 1


def test_pamps_ties_edge_cases_and_registry() -> None:
    """Verify tie-breaking, zero budget, empty pool, zero pop, empty scenarios, and registry."""
    ds = _make_ds(
        [["Grocery", "Healthcare"], ["Education", "Social support"], []],
        [50.0, 50.0, 0.0],
        "s1",
    )
    pool = construct_candidate_pool([ds], min_support=0.20, pattern_length=2)
    mems = build_multi_scenario_memberships({"s1": ds}, pool.candidates)

    # Identical optimum & budget=0
    r_b0 = select_pamps_mean(pool, mems, ["s1"], 0)
    assert r_b0.feasibility_status == "feasible_empty_budget"
    assert r_b0.selected_patterns == ()

    with pytest.raises(ValueError, match="nonnegative integer"):
        select_pamps_mean(pool, mems, ["s1"], -1)

    # Empty scenario collection
    r_empty_sc = select_pamps_worst(pool, mems, [], 1)
    assert r_empty_sc.feasibility_status == "infeasible_empty_scenarios"

    # Insufficient candidates
    r_insuff = select_pamps_mean(pool, mems, ["s1"], 5)
    assert r_insuff.feasibility_status == "infeasible_insufficient_candidates"

    # Zero total population
    ds_z = _make_ds([["Grocery", "Healthcare"]], [0.0], "s1")
    p_z = construct_candidate_pool([ds_z], min_support=0.50, pattern_length=2)
    m_z = build_multi_scenario_memberships({"s1": ds_z}, p_z.candidates)
    r_z = select_pamps_worst(p_z, m_z, ["s1"], 1)
    assert r_z.feasibility_status == "infeasible_zero_population"

    # Registry integration & determinism
    reg_m01 = select_patterns("M01_pamps_mean", pool, mems, ["s1"], 1)
    reg_m02 = select_patterns("M02_pamps_worst", pool, mems, ["s1"], 1)
    assert reg_m01.selected_patterns == reg_m02.selected_patterns
    assert reg_m01.selected_patterns == (("Grocery", "Healthcare"),)


@pytest.mark.parametrize("seed", [11, 42])
def test_pamps_randomized_oracle_parity(seed: int) -> None:
    """Verify M01/M02 match independent oracle and invariants on randomized inputs."""
    rng = np.random.default_rng(seed)
    vocab = ("Grocery", "Healthcare", "Education", "Social support")
    pops = rng.integers(0, 500, size=40).astype(float)
    pops[0] = 100.0  # ensure positive total pop

    ds_map = {}
    for sid in ("s1", "s2", "s3"):
        mat = rng.random((40, 4)) < 0.35
        txs = [[vocab[i] for i in range(4) if row[i]] for row in mat]
        ds_map[sid] = _make_ds(txs, pops.tolist(), sid)

    pool = construct_candidate_pool(list(ds_map.values()), min_support=0.05, pattern_length=2)
    mems = build_multi_scenario_memberships(ds_map, pool.candidates)
    table = build_combination_coverage_table(pool, mems, ["s1", "s2", "s3"], 2)

    m01 = select_pamps_mean(pool, mems, ["s1", "s2", "s3"], 2, coverage_table=table)
    m02 = select_pamps_worst(pool, mems, ["s1", "s2", "s3"], 2, coverage_table=table)
    oracle = run_independent_pamps_oracle(ds_map, pool, ["s1", "s2", "s3"], 2)

    assert m01.selected_patterns == oracle["m01_oracle_selected"]
    assert m02.selected_patterns == oracle["m02_oracle_selected"]
    inv = verify_pamps_mathematical_invariants(m01, m02, table, mems)
    assert inv["all_invariants_passed"] is True


def test_pamps_real_data_austin_integration() -> None:
    """Verify M01 and M02 on real D02 Parquet transactions for Austin."""
    paths = get_project_paths()
    scens = ["walking_30m_p35", "cycling_30m_p35", "driving_30m_p35"]
    if not (paths.data_processed / "transactions" / f"{scens[0]}.parquet").is_file():
        pytest.skip("D02 transaction parquet not found")

    ds_map = {
        s: load_transactions_from_parquet(
            paths.data_processed / "transactions" / f"{s}.parquet",
            scenario_id=s,
            city_ids=["austin"],
            partition_id="austin_only",
        )
        for s in scens
    }
    pool = construct_candidate_pool(list(ds_map.values()), min_support=0.05, pattern_length=2)
    mems = build_multi_scenario_memberships(ds_map, pool.candidates)
    table = build_combination_coverage_table(pool, mems, scens, 2)
    m01 = select_pamps_mean(pool, mems, scens, 2, coverage_table=table)
    m02 = select_pamps_worst(pool, mems, scens, 2, coverage_table=table)
    assert m01.feasibility_status == "feasible"
    assert m02.feasibility_status == "feasible"
    assert verify_pamps_mathematical_invariants(m01, m02, table, mems)["all_invariants_passed"]
