"""Unit, property-based, and integration tests for UrbanAccess Phase D03 mining engine."""

import math
from pathlib import Path

import numpy as np
import pytest

from urbanaccess.mining import (
    FPTree,
    build_transaction_dataset_from_lists,
    compute_min_support_count,
    compute_rule_metrics,
    construct_candidate_pool,
    generate_association_rules,
    load_transactions_from_parquet,
    run_apriori,
    run_exhaustive,
    run_fp_growth,
    verify_all_miners_agree,
)
from urbanaccess.mining.apriori import _generate_apriori_candidates
from urbanaccess.mining.fp_growth import _build_fp_tree
from urbanaccess.paths import get_project_paths


def test_transaction_representation_empty_and_multiplicity() -> None:
    """Verify empty transactions, duplicate transactions, and invalid input rejection."""
    ds = build_transaction_dataset_from_lists(
        [
            ["Healthcare", "Grocery"],  # unordered input -> canonicalized
            ["Grocery", "Healthcare"],  # identical multiplicity
            [],  # empty transaction preserved
        ]
    )
    assert ds.n_transactions == 3
    assert ds.transactions == (
        ("Grocery", "Healthcare"),
        ("Grocery", "Healthcare"),
        (),
    )

    with pytest.raises(ValueError, match="Duplicate item"):
        build_transaction_dataset_from_lists([["Grocery", "Grocery"]])

    with pytest.raises(ValueError, match="Unknown items"):
        build_transaction_dataset_from_lists([["UnknownService"]])


def test_support_boundary_and_empty_db() -> None:
    """Verify integer support counts, boundary equality, invalid thresholds, and empty DB."""
    assert compute_min_support_count(100, 0.05) == 5
    assert compute_min_support_count(21, 0.05) == 2

    with pytest.raises(ValueError, match="min_support"):
        compute_min_support_count(10, 0.0)
    with pytest.raises(ValueError, match="min_support"):
        compute_min_support_count(10, 1.5)

    empty_ds = build_transaction_dataset_from_lists([])
    assert run_apriori(empty_ds, min_support=0.05).itemsets == []
    assert run_fp_growth(empty_ds, min_support=0.05).itemsets == []
    assert run_exhaustive(empty_ds, min_support=0.05).itemsets == []

    # Exact boundary equality: 2 / 4 = 0.50 >= 0.50
    ds = build_transaction_dataset_from_lists(
        [["Grocery"], ["Grocery"], ["Education"], []]
    )
    res = run_apriori(ds, min_support=0.50)
    assert res.as_count_map() == {("Grocery",): 2}


def test_apriori_candidate_generation_and_pruning() -> None:
    """Verify Apriori join and downward-closure pruning."""
    vocab_idx = {"A": 0, "B": 1, "C": 2, "D": 3}
    # Missing ("B", "C") must prune ("A", "B", "C")
    prev = [("A", "B"), ("A", "C"), ("B", "D")]
    cands = _generate_apriori_candidates(prev, k=3, vocab_index=vocab_idx)
    assert cands == []

    prev2 = [("A", "B"), ("A", "C"), ("B", "C")]
    cands2 = _generate_apriori_candidates(prev2, k=3, vocab_index=vocab_idx)
    assert cands2 == [("A", "B", "C")]


def test_fp_tree_header_and_conditional_base() -> None:
    """Verify FP-tree construction, header counts, and conditional pattern base."""
    vocab_idx = {"A": 0, "B": 1, "C": 2}
    paths = [(("A", "B", "C"), 2), (("A", "B"), 1), (("C",), 1)]
    tree, order = _build_fp_tree(paths, min_support_count=2, vocab_index=vocab_idx)
    assert isinstance(tree, FPTree)
    assert tree.header_counts == {"A": 3, "B": 3, "C": 3}
    assert order == ["A", "B", "C"]
    cond_c = tree.extract_conditional_pattern_base("C")
    assert cond_c == [(["A", "B"], 2)]


def test_manual_fixture_all_miners_and_max_length() -> None:
    """Verify exact agreement across custom miners and mlxtend, plus max_length."""
    ds = build_transaction_dataset_from_lists(
        [
            ["Grocery", "Healthcare"],
            ["Grocery", "Healthcare", "Education"],
            ["Grocery"],
            [],
            ["Education", "Social support"],
            ["Grocery", "Healthcare"],
        ]
    )
    check = verify_all_miners_agree(ds, min_support=0.33, max_length=4)
    assert check["custom_agree"] is True
    assert check["mlxtend_apriori_agree"] is True
    assert check["mlxtend_fpgrowth_agree"] is True
    assert check["within_tolerance"] is True

    # Max length restriction = 1 -> only singletons
    res_l1 = run_fp_growth(ds, min_support=0.33, max_length=1)
    assert all(it.length == 1 for it in res_l1.itemsets)
    assert run_apriori(ds, min_support=0.33, max_length=1).as_count_map() == res_l1.as_count_map()


@pytest.mark.parametrize("seed", [7, 42, 99])
def test_randomized_property_agreement(seed: int) -> None:
    """Property-based check on randomized synthetic vocabularies > 4 items."""
    rng = np.random.default_rng(seed)
    vocab = tuple(f"V{i}" for i in range(6))
    mat = rng.random((120, 6)) < 0.35
    txs = [tuple(vocab[i] for i in range(6) if row[i]) for row in mat]
    ds = build_transaction_dataset_from_lists(txs, vocabulary=vocab)

    check = verify_all_miners_agree(ds, min_support=0.10, max_length=3)
    assert check["custom_agree"] is True
    assert check["mlxtend_apriori_agree"] is True
    assert check["mlxtend_fpgrowth_agree"] is True


def test_association_rules_and_zero_denominators() -> None:
    """Verify confidence, lift, filtering, and zero-denominator safety."""
    supp, sa, sb, conf, lift = compute_rule_metrics(2, 0, 2, 10)
    assert math.isnan(conf) and math.isnan(lift)

    ds = build_transaction_dataset_from_lists(
        [
            ["Grocery", "Healthcare"],
            ["Grocery", "Healthcare"],
            ["Grocery"],
            ["Education"],
        ]
    )
    res = run_apriori(ds, min_support=0.25)
    rules = generate_association_rules(res, ds.vocabulary)
    assert len(rules) == 2
    g_to_h = [r for r in rules if r.antecedent == ("Grocery",)][0]
    assert pytest.approx(g_to_h.confidence) == 2 / 3
    assert pytest.approx(g_to_h.lift) == (2 / 3) / (2 / 4)

    filtered = generate_association_rules(res, ds.vocabulary, min_confidence=0.9)
    assert len(filtered) == 1
    assert filtered[0].antecedent == ("Healthcare",)


def test_candidate_pool_cross_scenario_and_empty_pool() -> None:
    """Verify union-of-frequent candidate pool, infrequent scenario counts, and empty pool."""
    ds1 = build_transaction_dataset_from_lists(
        [["Grocery", "Healthcare"], ["Grocery", "Healthcare"], ["Education"], []],
        scenario_id="s1",
    )
    ds2 = build_transaction_dataset_from_lists(
        [["Education", "Social support"], ["Education", "Social support"], ["Grocery"], []],
        scenario_id="s2",
    )
    pool = construct_candidate_pool(
        [ds1, ds2], min_support=0.50, pattern_length=2, required_budget=2
    )
    assert pool.candidates == (("Grocery", "Healthcare"), ("Education", "Social support"))
    assert pool.support_counts["s1"][("Education", "Social support")] == 0
    assert pool.support_counts["s2"][("Grocery", "Healthcare")] == 0
    assert pool.meets_budget is True

    # Empty pool when support threshold is unachievable; threshold is NOT lowered
    empty_pool = construct_candidate_pool(
        [ds1, ds2], min_support=0.90, pattern_length=2, required_budget=2
    )
    assert empty_pool.is_empty is True
    assert empty_pool.meets_budget is False
    assert empty_pool.min_support == 0.90


def test_real_parquet_loading_isolation_and_reproducibility() -> None:
    """Verify Parquet loading, population preservation, training isolation, and determinism."""
    paths = get_project_paths()
    pq_path: Path = paths.data_processed / "transactions" / "walking_30m_p35.parquet"
    if not pq_path.is_file():
        pytest.skip("D02 transaction parquet not found")

    ds = load_transactions_from_parquet(
        pq_path,
        scenario_id="walking_30m_p35",
        city_ids=["austin", "boston"],
        partition_id="test_subset",
    )
    assert set(ds.city_ids) == {"austin", "boston"}
    assert len(ds.populations) == ds.n_transactions
    assert len(ds.record_ids) == ds.n_transactions

    r1 = run_apriori(ds, min_support=0.05, max_length=4)
    r2 = run_fp_growth(ds, min_support=0.05, max_length=4)
    assert r1.as_count_map() == r2.as_count_map()
