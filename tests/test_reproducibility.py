"""Dedicated Phase D10 reproducibility, reconciliation, and errata tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from urbanaccess.paths import get_project_paths
from urbanaccess.reproducibility import (
    NumericalPolicy,
    VerificationWorkspace,
    audit_repository_portability,
    compute_corrected_mean_worst_agreement,
    snapshot_directory_hashes,
    verify_frozen_manifests,
    verify_original_preservation,
    verify_raw_datasets,
)
from urbanaccess.reproducibility.artifact_comparison import _normalize_svg
from urbanaccess.reproducibility.canonical_comparison import compare_series_values


def test_isolated_workspace_guard(tmp_path: Path) -> None:
    """Ensure VerificationWorkspace blocks overwriting non-D10 original files."""
    orig = tmp_path / "orig"
    iso = tmp_path / "iso"
    orig.mkdir()
    iso.mkdir()
    ws = VerificationWorkspace(original_root=orig, isolated_root=iso)

    # Writing inside isolated root is allowed
    ws.assert_isolated(iso / "data" / "processed" / "accessibility_tracts.parquet")
    # Writing D10 audit inside orig is allowed
    ws.assert_isolated(orig / "results" / "audits" / "d10_final_summary.json")
    # Overwriting D07 metrics inside orig must be rejected
    with pytest.raises(PermissionError):
        ws.assert_isolated(orig / "results" / "metrics" / "d07_training_selection_results.parquet")


def test_original_preservation_snapshot(tmp_path: Path) -> None:
    """Verify snapshot_directory_hashes and verify_original_preservation detect edits."""
    sub = tmp_path / "results" / "metrics"
    sub.mkdir(parents=True)
    target = sub / "sample.csv"
    target.write_text("a,b\n1,2\n", encoding="utf-8")

    before = snapshot_directory_hashes(tmp_path, ("results/metrics",))
    after_ok = snapshot_directory_hashes(tmp_path, ("results/metrics",))
    res_ok = verify_original_preservation(before, after_ok)
    assert res_ok["preserved"] is True
    assert res_ok["modified_count"] == 0

    target.write_text("a,b\n1,3\n", encoding="utf-8")
    after_mod = snapshot_directory_hashes(tmp_path, ("results/metrics",))
    res_mod = verify_original_preservation(before, after_mod)
    assert res_mod["preserved"] is False
    assert res_mod["modified_count"] == 1


def test_numerical_comparison_policies() -> None:
    """Verify exact equality for ints/strings, NaN parity, and float tolerances."""
    policy = NumericalPolicy(float_atol=1e-12, float_rtol=1e-12)

    # Exact integers
    ok, diff, mis = compare_series_values(pd.Series([1, 2, 3]), pd.Series([1, 2, 3]), policy)
    assert ok and diff == 0.0 and mis == 0
    ok_bad, _, mis_bad = compare_series_values(pd.Series([1, 2, 3]), pd.Series([1, 2, 4]), policy)
    assert not ok_bad and mis_bad == 1

    # Float NaN equivalence (must not substitute 0 for NaN)
    s_nan = pd.Series([0.5, np.nan, 1.0])
    s_zero = pd.Series([0.5, 0.0, 1.0])
    ok_nan, _, _ = compare_series_values(s_nan, s_nan.copy(), policy)
    assert ok_nan
    ok_nan_zero, _, _ = compare_series_values(s_nan, s_zero, policy)
    assert not ok_nan_zero

    # Float within tolerance vs outside tolerance
    ok_tol, _, _ = compare_series_values(
        pd.Series([1.0]), pd.Series([1.0 + 1e-14]), policy
    )
    assert ok_tol
    ok_out, _, _ = compare_series_values(
        pd.Series([1.0]), pd.Series([1.0 + 1e-6]), policy
    )
    assert not ok_out


def test_feasible_agreement_excludes_joint_infeasibility(tmp_path: Path) -> None:
    """Verify jointly infeasible folds are excluded from feasible agreement rate."""
    pq_path = tmp_path / "train.parquet"
    df = pd.DataFrame(
        [
            # Config A: 2 feasible folds, 1 agree, 1 disagree -> 50%
            {"experiment_group": "E01", "config_id": "cfg_a", "fold_id": "f1",
             "method_id": "M01_pamps_mean", "feasibility_status": "feasible",
             "selected_patterns": "['A']"},
            {"experiment_group": "E01", "config_id": "cfg_a", "fold_id": "f1",
             "method_id": "M02_pamps_worst", "feasibility_status": "feasible",
             "selected_patterns": "['A']"},
            {"experiment_group": "E01", "config_id": "cfg_a", "fold_id": "f2",
             "method_id": "M01_pamps_mean", "feasibility_status": "feasible",
             "selected_patterns": "['A']"},
            {"experiment_group": "E01", "config_id": "cfg_a", "fold_id": "f2",
             "method_id": "M02_pamps_worst", "feasibility_status": "feasible",
             "selected_patterns": "['B']"},
            # Config B: 2 jointly infeasible folds -> excluded from feasible denominator
            {"experiment_group": "E08", "config_id": "cfg_infeas", "fold_id": "f1",
             "method_id": "M01_pamps_mean",
             "feasibility_status": "infeasible_insufficient_candidates",
             "selected_patterns": "[]"},
            {"experiment_group": "E08", "config_id": "cfg_infeas", "fold_id": "f1",
             "method_id": "M02_pamps_worst",
             "feasibility_status": "infeasible_insufficient_candidates",
             "selected_patterns": "[]"},
            {"experiment_group": "E08", "config_id": "cfg_infeas", "fold_id": "f2",
             "method_id": "M01_pamps_mean",
             "feasibility_status": "infeasible_insufficient_candidates",
             "selected_patterns": "[]"},
            {"experiment_group": "E08", "config_id": "cfg_infeas", "fold_id": "f2",
             "method_id": "M02_pamps_worst",
             "feasibility_status": "infeasible_insufficient_candidates",
             "selected_patterns": "[]"},
        ]
    )
    df.to_parquet(pq_path, index=False)

    summary_df, totals = compute_corrected_mean_worst_agreement(pq_path)
    assert totals["total_comparisons"] == 4
    assert totals["feasible_comparisons"] == 2
    assert totals["feasible_agreements"] == 1
    assert totals["feasible_disagreements"] == 1
    assert totals["jointly_infeasible"] == 2
    assert totals["feasible_agreement_rate"] == pytest.approx(0.5)

    infeas_row = summary_df[summary_df["config_id"] == "cfg_infeas"].iloc[0]
    assert bool(infeas_row["is_infeasible_config"]) is True
    assert pd.isna(infeas_row["feasible_agreement_rate"])


def test_svg_normalization_strips_volatile_ids() -> None:
    """Verify SVG normalization strips volatile IDs and dates."""
    s1 = '<svg><dc:date>2026-01-01</dc:date><path id="p123" xlink:href="#p123"/></svg>'
    s2 = '<svg><dc:date>2026-12-15</dc:date><path id="p999" xlink:href="#p999"/></svg>'
    assert _normalize_svg(s1) == _normalize_svg(s2)


def test_raw_data_and_portability_on_repo() -> None:
    """Verify raw dataset integrity, frozen manifests, and repository portability."""
    paths = get_project_paths()
    raw_df = verify_raw_datasets(paths.data_raw)
    assert (raw_df["status"] == "PASS").all()

    mf_check = verify_frozen_manifests(paths.root)
    assert mf_check["all_verified"] is True, json.dumps(mf_check["mismatches"])

    port_df = audit_repository_portability(paths.root)
    assert (port_df["status"] == "PASS").all()
