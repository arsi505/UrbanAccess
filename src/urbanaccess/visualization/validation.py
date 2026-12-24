"""Source-change verification, frozen-input checks, and numerical validation for D09."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pandas as pd

from urbanaccess.baselines.membership import build_multi_scenario_memberships
from urbanaccess.baselines.registry import select_patterns
from urbanaccess.evaluation.heldout import evaluate_frozen_selection
from urbanaccess.mining.candidate_pool import construct_candidate_pool
from urbanaccess.mining.transactions import TransactionDataset, load_transactions_from_parquet
from urbanaccess.paths import ProjectPaths
from urbanaccess.visualization.data_sources import sha256_file

EXPECTED_ACCESSIBILITY_SHA256 = "78F738B8E380C4E9BECFBC3B7B12A75D7DCDF3E7D77192193E069627E88C59D7"


def _slice_dataset(
    ds: TransactionDataset, allowed_cities: set[str], pid: str
) -> TransactionDataset:
    idx = [i for i, c in enumerate(ds.city_ids) if c in allowed_cities]
    return replace(
        ds,
        transactions=tuple(ds.transactions[i] for i in idx),
        record_ids=tuple(ds.record_ids[i] for i in idx),
        city_ids=tuple(ds.city_ids[i] for i in idx),
        geoids=tuple(ds.geoids[i] for i in idx),
        populations=tuple(ds.populations[i] for i in idx),
        partition_id=pid,
    )


def verify_frozen_inputs(paths: ProjectPaths) -> dict[str, Any]:
    """Verify frozen D01-D08 manifests and canonical accessibility SHA-256."""
    checks: list[dict[str, Any]] = []
    manifest_files = sorted(paths.data_manifests.glob("d0*_output_manifest.json"))
    mismatches = 0
    for mf in manifest_files:
        payload = json.loads(mf.read_text(encoding="utf-8"))
        entries = payload.get("outputs", payload.get("files", {}))
        if isinstance(entries, dict):
            iter_items = entries.items()
        elif isinstance(entries, list):
            iter_items = [(e["path"], e["sha256"]) for e in entries if "path" in e]
        else:
            iter_items = []
        for rel_path, expected_val in iter_items:
            expected_hash = (
                expected_val["sha256"] if isinstance(expected_val, dict) else expected_val
            )
            target = paths.root / rel_path.replace("\\", "/")
            if not target.exists():
                mismatches += 1
                checks.append({"manifest": mf.name, "path": rel_path, "status": "missing"})
                continue
            actual = sha256_file(target)
            ok = actual.upper() == str(expected_hash).upper()
            if not ok:
                mismatches += 1
            checks.append({"manifest": mf.name, "path": rel_path, "ok": ok})

    d02_proc = json.loads(
        (paths.data_manifests / "d02_processed_manifest.json").read_text(encoding="utf-8")
    )
    canon_sha = str(
        d02_proc.get("accessibility_tracts_parquet", {}).get("canonical_content_sha256", "")
    ).upper()
    canon_ok = canon_sha == EXPECTED_ACCESSIBILITY_SHA256
    return {
        "manifests_checked": len(manifest_files),
        "total_artifact_checks": len(checks),
        "mismatches": mismatches,
        "canonical_accessibility_sha256": canon_sha,
        "canonical_sha256_matches": canon_ok,
        "all_frozen_inputs_valid": mismatches == 0 and canon_ok,
    }


def verify_d08_baseline_source_changes(paths: ProjectPaths) -> dict[str, Any]:
    """Independently re-run B01-B05 on primary E03_E04 47 folds and verify D07 parity."""
    folds_raw = json.loads(
        (paths.data_manifests / "d02_grouped_cv_folds.json").read_text(encoding="utf-8")
    )
    folds = folds_raw["folds"] if isinstance(folds_raw, dict) else folds_raw
    primary_scenarios = ["walking_30m_p35", "cycling_30m_p35", "driving_30m_p35"]

    frozen_train = pd.read_parquet(paths.results_metrics / "d07_training_selection_results.parquet")
    frozen_train = frozen_train[
        (frozen_train["config_id"] == "primary_30m_p35_len2_k2")
        & (frozen_train["experiment_group"] == "E03_E04")
    ].copy()

    frozen_eval = pd.read_parquet(paths.results_metrics / "d07_city_scenario_results.parquet")
    frozen_eval = frozen_eval[
        (frozen_eval["config_id"] == "primary_30m_p35_len2_k2")
        & (frozen_eval["experiment_group"] == "E03_E04")
    ].copy()

    full_dbs = {
        s: load_transactions_from_parquet(
            paths.data_processed / "transactions" / f"{s}.parquet",
            scenario_id=s,
        )
        for s in primary_scenarios
    }

    methods = [
        "B01_random",
        "B02_support_ranking",
        "B03_weighted_support_ranking",
        "B04_single_scenario_exact",
        "B05_unweighted_multiscenario_exact",
    ]

    selection_mismatches = 0
    objective_max_diff = 0.0
    eval_cov_max_diff = 0.0
    numerator_mismatches = 0
    denominator_mismatches = 0
    selection_checks = 0
    eval_checks = 0

    for fold in folds:
        fold_id = fold["fold_id"]
        train_cities = set(fold["train_cities"])
        eval_cities = set(fold["eval_cities"])

        train_slice = {
            s: _slice_dataset(db, train_cities, f"{fold_id}_train") for s, db in full_dbs.items()
        }
        eval_slice = {
            s: _slice_dataset(db, eval_cities, f"{fold_id}_eval") for s, db in full_dbs.items()
        }

        pool = construct_candidate_pool(
            scenario_datasets=[train_slice[s] for s in primary_scenarios],
            min_support=0.05,
            pattern_length=2,
            algorithm="fp_growth",
            partition_id=fold_id,
            required_budget=2,
        )
        mems = build_multi_scenario_memberships(train_slice, pool.candidates)

        for m in methods:
            res = select_patterns(
                method_id=m,
                candidate_pool=pool,
                memberships=mems,
                scenarios=primary_scenarios,
                budget=2,
                config={"nominal_scenario": "walking_30m_p35", "seed": 42},
            )
            sel_str = " ; ".join(" + ".join(p) for p in res.selected_patterns)
            f_row = frozen_train[
                (frozen_train["fold_id"] == fold_id) & (frozen_train["method_id"] == m)
            ].iloc[0]
            selection_checks += 1
            if sel_str != str(f_row["selected_patterns"]):
                selection_mismatches += 1
            if pd.notna(f_row["train_objective_value"]) and pd.notna(res.training_objective_value):
                obj_diff = abs(
                    float(res.training_objective_value) - float(f_row["train_objective_value"])
                )
                objective_max_diff = max(objective_max_diff, obj_diff)

            ev = evaluate_frozen_selection(
                selected_patterns=res.selected_patterns,
                method_id=m,
                method_variant="primary",
                eval_datasets=eval_slice,
                scenarios=primary_scenarios,
            )
            for _, c_row in ev["city_results"].iterrows():
                cid = str(c_row["city_id"])
                e_row = frozen_eval[
                    (frozen_eval["fold_id"] == fold_id)
                    & (frozen_eval["method_id"] == m)
                    & (frozen_eval["city_id"] == cid)
                ].iloc[0]
                if int(round(float(c_row["total_population"]))) != int(
                    round(float(e_row["total_population"]))
                ):
                    denominator_mismatches += 1
                eval_cov_max_diff = max(
                    eval_cov_max_diff,
                    abs(float(c_row["worst_coverage"]) - float(e_row["worst_coverage"])),
                    abs(float(c_row["mean_coverage"]) - float(e_row["mean_coverage"])),
                )
                for s in primary_scenarios:
                    eval_checks += 1
                    cov_diff = abs(float(c_row[f"cov_{s}"]) - float(e_row[f"cov_{s}"]))
                    eval_cov_max_diff = max(eval_cov_max_diff, cov_diff)
                    num_actual = float(c_row[f"cov_{s}"]) * float(c_row["total_population"])
                    num_frozen = float(e_row[f"cov_{s}"]) * float(e_row["total_population"])
                    if abs(num_actual - num_frozen) > 1e-4:
                        numerator_mismatches += 1

    passed = (
        selection_mismatches == 0
        and objective_max_diff <= 1e-12
        and eval_cov_max_diff <= 1e-12
        and numerator_mismatches == 0
        and denominator_mismatches == 0
    )
    report = {
        "modified_files_inspected": [
            "src/urbanaccess/baselines/random_selection.py",
            "src/urbanaccess/baselines/support_ranking.py",
            "src/urbanaccess/baselines/weighted_support.py",
            "src/urbanaccess/baselines/single_scenario.py",
            "src/urbanaccess/baselines/unweighted_multiscenario.py",
        ],
        "git_history_available": False,
        "verification_method": "Isolated in-memory re-execution of B01-B05 on primary 47 folds",
        "selection_checks": selection_checks,
        "selection_mismatches": selection_mismatches,
        "objective_max_abs_diff": float(objective_max_diff),
        "eval_checks": eval_checks,
        "numerator_mismatches": numerator_mismatches,
        "denominator_mismatches": denominator_mismatches,
        "eval_coverage_max_abs_diff": float(eval_cov_max_diff),
        "exact_parity_verified": bool(passed),
        "conclusion": (
            "D08 import-path refactoring (urbanaccess.evaluation -> "
            "urbanaccess.evaluation.primitives) produced zero computational discrepancies."
            if passed
            else "Discrepancy detected."
        ),
    }
    out_path = paths.results_audits / "d09_source_change_verification.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
