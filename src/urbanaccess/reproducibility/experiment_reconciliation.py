"""Reconciliation of D03-D07 algorithmic, historical, and experimental outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from urbanaccess.reproducibility.canonical_comparison import NumericalPolicy, compare_series_values


def reconcile_algorithm_audits(
    orig_audits_dir: Path,
    iso_audits_dir: Path,
    policy: NumericalPolicy = NumericalPolicy(),
) -> pd.DataFrame:
    """Reconcile D03 mining, D04 benchmarks, D05 PAMPS, and D06 historical outputs."""
    checks = [
        ("D03", "d03_algorithm_agreement.csv", ["scenario_id", "city_id", "min_support"]),
        ("D03", "d03_support_verification.csv", ["scenario_id", "itemset"]),
        ("D03", "d03_synthetic_verification.csv", ["config_id"]),
        ("D03", "d03_partition_isolation.csv", ["fold_id"]),
        ("D04", "d04_benchmark_correctness.csv", ["partition_id", "method_id"]),
        ("D04", "d04_optimality_verification.csv", ["partition_id", "method_id"]),
        ("D04", "d04_candidate_pool_fairness.csv", ["partition_id"]),
        ("D04", "d04_feasibility_checks.csv", ["config_id"]),
        ("D05", "d05_optimality_verification.csv", ["partition_id", "method_id"]),
        ("D05", "d05_mathematical_invariants.csv", ["partition_id", "method_id"]),
        ("D05", "d05_cross_method_training_checks.csv", ["partition_id"]),
        ("D06", "d06_numerical_reconciliation.csv", ["target_id"]),
        ("D06", "d06_methodology_reconciliation.csv", ["item_id"]),
    ]

    rows: list[dict[str, Any]] = []
    for phase, filename, sort_cols in checks:
        op = orig_audits_dir / filename
        ip = iso_audits_dir / filename
        if not op.is_file() or not ip.is_file():
            rows.append(
                {
                    "phase": phase,
                    "artifact": filename,
                    "orig_rows": 0,
                    "iso_rows": 0,
                    "mismatches": 1,
                    "max_abs_diff": float("inf"),
                    "status": "FAIL",
                }
            )
            continue

        df_o = pd.read_csv(op)
        df_i = pd.read_csv(ip)
        valid_sort = [c for c in sort_cols if c in df_o.columns and c in df_i.columns]
        if valid_sort:
            df_o = df_o.sort_values(valid_sort).reset_index(drop=True)
            df_i = df_i.sort_values(valid_sort).reset_index(drop=True)

        mismatches = 0
        max_diff = 0.0
        if len(df_o) != len(df_i) or list(df_o.columns) != list(df_i.columns):
            mismatches = abs(len(df_o) - len(df_i)) + 1
            max_diff = float("inf")
        else:
            for col in df_o.columns:
                if "time" in col.lower() or "duration" in col.lower() or "memory" in col.lower():
                    continue
                ok, diff, n_mis = compare_series_values(df_o[col], df_i[col], policy)
                if np.isfinite(diff):
                    max_diff = max(max_diff, diff)
                if not ok:
                    mismatches += n_mis

        rows.append(
            {
                "phase": phase,
                "artifact": filename,
                "orig_rows": len(df_o),
                "iso_rows": len(df_i),
                "mismatches": mismatches,
                "max_abs_diff": max_diff,
                "status": "PASS" if mismatches == 0 else "FAIL",
            }
        )
    return pd.DataFrame(rows)


def reconcile_d07_experiments(
    orig_root: Path,
    iso_root: Path,
    policy: NumericalPolicy = NumericalPolicy(),
) -> pd.DataFrame:
    """Reconcile D07 experiment inventory (5,609 entries) and all E01-E09 outputs."""
    rows: list[dict[str, Any]] = []

    # 1. Inventory reconciliation
    orig_inv = pd.read_csv(orig_root / "data" / "manifests" / "d07_experiment_inventory.csv")
    iso_inv = pd.read_csv(iso_root / "data" / "manifests" / "d07_experiment_inventory.csv")
    inv_ok = len(orig_inv) == len(iso_inv) == 5609 and orig_inv.equals(iso_inv)
    rows.append(
        {
            "artifact": "d07_experiment_inventory.csv",
            "category": "inventory",
            "orig_rows": len(orig_inv),
            "iso_rows": len(iso_inv),
            "mismatches": 0 if inv_ok else 1,
            "max_abs_diff": 0.0 if inv_ok else 1.0,
            "status": "PASS" if inv_ok else "FAIL",
        }
    )

    # 2. Execution completeness JSON
    orig_comp = json.loads(
        (orig_root / "results" / "audits" / "d07_execution_completeness.json").read_text("utf-8")
    )
    iso_comp = json.loads(
        (iso_root / "results" / "audits" / "d07_execution_completeness.json").read_text("utf-8")
    )
    expected_groups = [f"E0{i}" for i in range(1, 10)]
    comp_ok = all(
        iso_comp.get(g, {}).get("status") == "completed"
        and iso_comp.get(g, {}).get("details") == orig_comp.get(g, {}).get("details")
        for g in expected_groups
    )
    rows.append(
        {
            "artifact": "d07_execution_completeness.json",
            "category": "completeness",
            "orig_rows": len(orig_comp),
            "iso_rows": len(iso_comp),
            "mismatches": 0 if comp_ok else 1,
            "max_abs_diff": 0.0 if comp_ok else 1.0,
            "status": "PASS" if comp_ok else "FAIL",
        }
    )

    # 3. All deterministic D07 result parquet/csv tables in results/metrics
    metric_files = [
        (
            "d07_training_selection_results.parquet",
            ["experiment_group", "config_id", "fold_id", "method_id"],
        ),
        (
            "d07_city_scenario_results.parquet",
            ["experiment_group", "config_id", "fold_id", "city_id", "method_id"],
        ),
        ("d07_e09_ablation_results.csv", ["ablation_id", "city_id"]),
        ("d07_random_expectation.csv", ["experiment_group", "config_id", "fold_id", "city_id"]),
        ("d07_e01_mining_correctness.csv", ["scenario_id", "min_support"]),
        ("d07_e03_benchmark_results.csv", ["method_id", "city_id"]),
        ("d07_e04_cross_city_results.csv", ["fold_id", "method_id"]),
        ("d07_e05_transport_sensitivity.csv", ["config_id", "fold_id", "city_id", "method_id"]),
        ("d07_e06_travel_time_sensitivity.csv", ["config_id", "fold_id", "city_id", "method_id"]),
        ("d07_e07_percentile_sensitivity.csv", ["config_id", "fold_id", "city_id", "method_id"]),
        ("d07_e08_pattern_configuration.csv", ["config_id", "fold_id", "city_id", "method_id"]),
        ("d07_association_rules.csv", ["scenario_id", "antecedents", "consequents"]),
        ("d07_failure_cases.csv", ["city_id"]),
    ]

    for fname, sort_cols in metric_files:
        op = orig_root / "results" / "metrics" / fname
        ip = iso_root / "results" / "metrics" / fname
        if not op.is_file() or not ip.is_file():
            rows.append(
                {
                    "artifact": fname,
                    "category": "metrics",
                    "orig_rows": 0,
                    "iso_rows": 0,
                    "mismatches": 1,
                    "max_abs_diff": float("inf"),
                    "status": "FAIL",
                }
            )
            continue

        df_o = pd.read_parquet(op) if fname.endswith(".parquet") else pd.read_csv(op)
        df_i = pd.read_parquet(ip) if fname.endswith(".parquet") else pd.read_csv(ip)
        valid_sort = [c for c in sort_cols if c in df_o.columns and c in df_i.columns]
        if valid_sort:
            df_o = df_o.sort_values(valid_sort).reset_index(drop=True)
            df_i = df_i.sort_values(valid_sort).reset_index(drop=True)

        mismatches = 0
        max_diff = 0.0
        if len(df_o) != len(df_i) or list(df_o.columns) != list(df_i.columns):
            mismatches = abs(len(df_o) - len(df_i)) + 1
            max_diff = float("inf")
        else:
            for col in df_o.columns:
                if "time" in col.lower() or "duration" in col.lower() or "memory" in col.lower():
                    continue
                ok, diff, n_mis = compare_series_values(df_o[col], df_i[col], policy)
                if np.isfinite(diff):
                    max_diff = max(max_diff, diff)
                if not ok:
                    mismatches += n_mis

        rows.append(
            {
                "artifact": fname,
                "category": "metrics",
                "orig_rows": len(df_o),
                "iso_rows": len(df_i),
                "mismatches": mismatches,
                "max_abs_diff": max_diff,
                "status": "PASS" if mismatches == 0 else "FAIL",
            }
        )

    return pd.DataFrame(rows)
