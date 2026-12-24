"""Unit and integration tests for UrbanAccess Phase D08 statistics package."""

import math

import numpy as np
import pandas as pd
import pytest

from urbanaccess.statistics import (
    aggregate_city_results_to_groups,
    block_bootstrap_paired_diff,
    build_scientific_claim_registry,
    compute_descriptive_stats,
    compute_paired_comparison,
    compute_paired_effect_sizes,
    holm_bonferroni_adjust,
    run_exploratory_paired_tests,
)


def test_descriptive_stats_and_missing_handling() -> None:
    """Verify descriptive stats, quartiles, IQR, and NaN counting."""
    df = pd.DataFrame(
        {
            "method_id": ["M1", "M1", "M1", "M1"],
            "worst_coverage": [0.1, 0.2, 0.3, float("nan")],
        }
    )
    res = compute_descriptive_stats(df, ["method_id"], ["worst_coverage"])
    assert res["n_valid"].iloc[0] == 3
    assert res["n_undefined"].iloc[0] == 1
    assert pytest.approx(res["mean"].iloc[0]) == 0.2
    assert pytest.approx(res["median"].iloc[0]) == 0.2
    assert pytest.approx(res["iqr"].iloc[0]) == 0.1


def test_paired_comparison_effect_sizes_and_zero_variance() -> None:
    """Verify paired diffs, win/tie/loss, redundancy reversal, and zero-variance handling."""
    df_a = pd.DataFrame({"city_id": ["c1", "c2", "c3"], "val": [0.5, 0.4, 0.2]})
    df_b = pd.DataFrame({"city_id": ["c1", "c2", "c3"], "val": [0.4, 0.4, 0.3]})

    comp, diffs = compute_paired_comparison(df_a, df_b, "city_id", "val", lower_is_better=False)
    assert (comp["wins_a"], comp["ties"], comp["losses_a"]) == (1, 1, 1)
    assert pytest.approx(comp["pct_point_diff"]) == 0.0

    # Lower is better (redundancy) reverses wins and losses
    comp_rev, _ = compute_paired_comparison(df_a, df_b, "city_id", "val", lower_is_better=True)
    assert (comp_rev["wins_a"], comp_rev["ties"], comp_rev["losses_a"]) == (1, 1, 1)

    # Zero-variance differences must return exact_observed_equality and NaN dz
    zero_diffs = np.zeros(5, dtype=np.float64)
    eff_z = compute_paired_effect_sizes(zero_diffs, mean_b=0.4)
    assert eff_z["effect_status"] == "exact_observed_equality"
    assert math.isnan(eff_z["standardized_dz"])

    tests_z = run_exploratory_paired_tests(zero_diffs, "M02_vs_M01")
    assert all(t["status"] == "not_performed_exact_zero_differences" for t in tests_z)


def test_block_bootstrap_reproducibility_and_group_aggregation() -> None:
    """Verify deterministic block bootstrap CIs and geographical-group aggregation."""
    df_a = pd.DataFrame(
        {
            "city_id": ["c1", "c2", "c3", "c4"],
            "eval_group": ["g1", "g1", "g2", "g3"],
            "method_id": ["M1"] * 4,
            "worst_coverage": [0.50, 0.52, 0.45, 0.48],
        }
    )
    df_b = pd.DataFrame(
        {
            "city_id": ["c1", "c2", "c3", "c4"],
            "eval_group": ["g1", "g1", "g2", "g3"],
            "method_id": ["B1"] * 4,
            "worst_coverage": [0.40, 0.42, 0.40, 0.44],
        }
    )

    grp_a = aggregate_city_results_to_groups(df_a, ["worst_coverage"])
    assert len(grp_a) == 3

    b1 = block_bootstrap_paired_diff(
        df_a, df_b, "city_id", "eval_group", "worst_coverage", n_resamples=200, seed=42
    )
    b2 = block_bootstrap_paired_diff(
        df_a, df_b, "city_id", "eval_group", "worst_coverage", n_resamples=200, seed=42
    )
    assert b1["ci_lower"] == b2["ci_lower"]
    assert b1["ci_upper"] == b2["ci_upper"]
    assert b1["n_blocks"] == 3


def test_holm_bonferroni_and_claim_registry() -> None:
    """Verify Holm-Bonferroni adjustment and claim registry approved/prohibited separation."""
    adj = holm_bonferroni_adjust([0.01, 0.04, float("nan"), 0.03])
    assert pytest.approx(adj[0]) == 0.03
    assert pytest.approx(adj[3]) == 0.06
    assert pytest.approx(adj[1]) == 0.06
    assert math.isnan(adj[2])

    claims = build_scientific_claim_registry(0.38, 0.33, 0.33, 0.38, 0.59, 0.69)
    assert any(c["approved"] for c in claims)
    assert any(not c["approved"] for c in claims)
