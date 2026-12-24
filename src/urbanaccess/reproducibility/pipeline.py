"""End-to-end Phase D10 reproducibility verification and reconciliation pipeline."""

from __future__ import annotations

import json
import logging
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from urbanaccess.ingestion.hashing import sha256_file
from urbanaccess.reproducibility.artifact_comparison import (
    compute_corrected_mean_worst_agreement,
    export_corrected_t09_tables,
    reconcile_d08_statistics,
    reconcile_d09_figures_and_tables,
)
from urbanaccess.reproducibility.canonical_comparison import (
    NumericalPolicy,
    compare_all_81_scenarios,
    compare_canonical_dataset,
    verify_geographical_partitions,
)
from urbanaccess.reproducibility.claim_validation import (
    audit_repository_portability,
    validate_scientific_claims,
)
from urbanaccess.reproducibility.environment import get_git_revision, verify_python_environment
from urbanaccess.reproducibility.experiment_reconciliation import (
    reconcile_algorithm_audits,
    reconcile_d07_experiments,
)
from urbanaccess.reproducibility.integrity import verify_frozen_manifests, verify_raw_datasets
from urbanaccess.reproducibility.workspace import (
    VerificationWorkspace,
    snapshot_directory_hashes,
    verify_original_preservation,
)


def _setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("urbanaccess.d10")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def run_d10_verification(
    original_root: Path,
    isolated_root: Path,
    isolated_python: Path | None = None,
) -> dict[str, Any]:
    """Run full D10 verification comparing isolated regeneration against original outputs."""
    t0 = time.perf_counter()
    tracemalloc.start()

    ws = VerificationWorkspace(original_root=original_root, isolated_root=isolated_root)
    orig = ws.original_paths
    iso = ws.isolated_paths

    logger = _setup_logger(orig.results_logs / "d10_execution.log")
    logger.info("Starting Phase D10 verification: orig=%s iso=%s", original_root, isolated_root)

    # 1. Pre-check snapshot of frozen D01-D09 original artifacts (exclude d10_* files)
    frozen_subdirs = (
        "data/raw",
        "data/processed",
        "data/manifests",
        "results/metrics",
        "results/statistics",
    )
    before_snap = {
        k: v
        for k, v in snapshot_directory_hashes(original_root, frozen_subdirs).items()
        if "/d10_" not in k
    }
    raw_df = verify_raw_datasets(orig.data_raw)
    frozen_manifest_check = verify_frozen_manifests(original_root)
    git_info = get_git_revision(original_root)

    # Save d10_input_manifest.json
    input_manifest = {
        "phase": "D10",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_root": str(original_root),
        "isolated_root": str(isolated_root),
        "git": git_info,
        "raw_data": raw_df.to_dict(orient="records"),
        "frozen_manifests": frozen_manifest_check,
        "config_hashes": snapshot_directory_hashes(original_root, ("configs",)),
        "src_hashes": snapshot_directory_hashes(original_root, ("src",)),
    }
    orig.data_manifests.mkdir(parents=True, exist_ok=True)
    input_manifest_path = orig.data_manifests / "d10_input_manifest.json"
    input_manifest_path.write_text(json.dumps(input_manifest, indent=2), encoding="utf-8")

    # 2. Environment verification
    iso_py = isolated_python or (isolated_root / ".venv" / "Scripts" / "python.exe")
    env_report = verify_python_environment(
        python_exe=iso_py if iso_py.is_file() else None,
        lock_path=original_root / "requirements.lock",
    )
    env_path = orig.results_audits / "d10_environment_verification.json"
    env_path.write_text(json.dumps(env_report, indent=2), encoding="utf-8")

    # 3. Raw integrity CSV
    raw_path = orig.results_audits / "d10_raw_integrity.csv"
    raw_df.to_csv(raw_path, index=False)

    # 4. Canonical dataset, 81 scenarios, geographical partitions
    policy = NumericalPolicy()
    ds_df = compare_canonical_dataset(orig.data_processed, iso.data_processed, policy)
    ds_path = orig.results_audits / "d10_dataset_regeneration.csv"
    ds_df.to_csv(ds_path, index=False)

    sc_df = compare_all_81_scenarios(
        orig.data_processed, iso.data_processed, orig.data_manifests, policy
    )
    sc_path = orig.results_audits / "d10_scenario_regeneration.csv"
    sc_df.to_csv(sc_path, index=False)

    part_df = verify_geographical_partitions(orig.data_manifests, iso.data_manifests)
    part_path = orig.results_audits / "d10_partition_verification.csv"
    part_df.to_csv(part_path, index=False)

    # 5. D03-D06 algorithm & historical reconciliation
    alg_df = reconcile_algorithm_audits(orig.results_audits, iso.results_audits, policy)
    alg_path = orig.results_audits / "d10_algorithm_verification.csv"
    alg_df.to_csv(alg_path, index=False)

    # 6. Full D07 experiment reconciliation
    exp_df = reconcile_d07_experiments(original_root, isolated_root, policy)
    exp_path = orig.results_audits / "d10_experiment_reconciliation.csv"
    exp_df.to_csv(exp_path, index=False)

    # 7. D08 statistical reconciliation + mandatory agreement correction
    stat_df = reconcile_d08_statistics(orig.results_statistics, iso.results_statistics, policy)
    stat_path = orig.results_audits / "d10_statistical_reconciliation.csv"
    stat_df.to_csv(stat_path, index=False)

    corr_mw_df, agreement_totals = compute_corrected_mean_worst_agreement(
        iso.results_metrics / "d07_training_selection_results.parquet"
    )
    corr_t09_paths = export_corrected_t09_tables(corr_mw_df, orig.root / "results" / "tables")

    # 8. D09 figures & tables reconciliation
    fig_df, tbl_df = reconcile_d09_figures_and_tables(
        orig.root / "results", iso.root / "results", policy
    )
    fig_path = orig.results_audits / "d10_figure_reconciliation.csv"
    tbl_path = orig.results_audits / "d10_table_reconciliation.csv"
    fig_df.to_csv(fig_path, index=False)
    tbl_df.to_csv(tbl_path, index=False)

    # 9. Scientific claims & portability audit
    claim_df = validate_scientific_claims(iso.results_statistics, agreement_totals)
    claim_path = orig.results_audits / "d10_claim_verification.csv"
    claim_df.to_csv(claim_path, index=False)

    port_df = audit_repository_portability(original_root)
    port_path = orig.results_audits / "d10_portability_audit.csv"
    port_df.to_csv(port_path, index=False)

    # 10. Discrepancy register (including resolved D08 agreement denominator erratum)
    discrepancies: list[dict[str, Any]] = [
        {
            "discrepancy_id": "DISC_001_AGREEMENT_DENOMINATOR",
            "phase": "D08/D09",
            "severity": "moderate",
            "description": (
                "D08 d08_mean_worst_analysis.csv counted 47 jointly infeasible E08_len4_k2 folds "
                "as identical selections (940/1128 = 83.33% instead of 893/1081 = 82.61%)."
            ),
            "resolution": (
                "Preserved frozen D08 file; generated authoritative corrected artifacts "
                "(d10_corrected_mean_worst_analysis.csv, d10_corrected_T09_mean_worst_agreement.*, "
                "d10_corrected_scientific_claim_registry.json, "
                "d10_corrected_research_question_assessment.csv) "
                "and documented in docs/SCIENTIFIC_ERRATA.md."
            ),
            "status": "RESOLVED",
        }
    ]
    for name, df in [
        ("raw_integrity", raw_df),
        ("dataset_regeneration", ds_df),
        ("scenario_regeneration", sc_df),
        ("partition_verification", part_df),
        ("algorithm_verification", alg_df),
        ("experiment_reconciliation", exp_df),
        ("statistical_reconciliation", stat_df),
        ("figure_reconciliation", fig_df),
        ("table_reconciliation", tbl_df),
        ("claim_verification", claim_df),
        ("portability_audit", port_df),
    ]:
        failed = df[df["status"] != "PASS"]
        for idx, row in failed.iterrows():
            discrepancies.append(
                {
                    "discrepancy_id": f"DISC_{name}_{idx}",
                    "phase": "D10",
                    "severity": "critical",
                    "description": f"{name} check failed: {row.to_dict()}",
                    "resolution": "UNRESOLVED",
                    "status": "OPEN",
                }
            )

    disc_df = pd.DataFrame(discrepancies)
    disc_path = orig.results_audits / "d10_discrepancy_register.csv"
    disc_df.to_csv(disc_path, index=False)

    # 11. Verify original frozen D01-D09 files were not modified
    after_snap = {
        k: v
        for k, v in snapshot_directory_hashes(original_root, frozen_subdirs).items()
        if "/d10_" not in k
    }
    preservation = verify_original_preservation(before_snap, after_snap)

    elapsed = time.perf_counter() - t0
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    open_discrepancies = int((disc_df["status"] != "PASS").sum()) if "status" in disc_df else 0
    open_critical = int((disc_df["status"] == "OPEN").sum())

    overall_pass = (
        env_report["environment_ok"]
        and preservation["preserved"]
        and open_critical == 0
        and (raw_df["status"] == "PASS").all()
        and (ds_df["status"] == "PASS").all()
        and (sc_df["status"] == "PASS").all()
        and (part_df["status"] == "PASS").all()
        and (alg_df["status"] == "PASS").all()
        and (exp_df["status"] == "PASS").all()
        and (stat_df["status"] == "PASS").all()
        and (fig_df["status"] == "PASS").all()
        and (tbl_df["status"] == "PASS").all()
        and (claim_df["status"] == "PASS").all()
        and (port_df["status"] == "PASS").all()
    )

    summary = {
        "phase": "D10",
        "overall_status": "PASS" if overall_pass else "FAIL",
        "duration_seconds": round(elapsed, 3),
        "peak_traced_memory_mb": round(peak_mem / (1024 * 1024), 3),
        "environment_ok": env_report["environment_ok"],
        "exact_lock_parity": env_report["exact_lock_parity"],
        "original_preserved": preservation["preserved"],
        "checks_passed": {
            "raw_integrity": f"{(raw_df['status'] == 'PASS').sum()}/{len(raw_df)}",
            "dataset_regeneration": f"{(ds_df['status'] == 'PASS').sum()}/{len(ds_df)}",
            "scenario_regeneration": f"{(sc_df['status'] == 'PASS').sum()}/{len(sc_df)}",
            "partition_verification": f"{(part_df['status'] == 'PASS').sum()}/{len(part_df)}",
            "algorithm_verification": f"{(alg_df['status'] == 'PASS').sum()}/{len(alg_df)}",
            "experiment_reconciliation": f"{(exp_df['status'] == 'PASS').sum()}/{len(exp_df)}",
            "statistical_reconciliation": f"{(stat_df['status'] == 'PASS').sum()}/{len(stat_df)}",
            "figure_reconciliation": f"{(fig_df['status'] == 'PASS').sum()}/{len(fig_df)}",
            "table_reconciliation": f"{(tbl_df['status'] == 'PASS').sum()}/{len(tbl_df)}",
            "claim_verification": f"{(claim_df['status'] == 'PASS').sum()}/{len(claim_df)}",
            "portability_audit": f"{(port_df['status'] == 'PASS').sum()}/{len(port_df)}",
        },
        "agreement_totals": agreement_totals,
        "open_critical_discrepancies": open_critical,
        "total_discrepancy_records": open_discrepancies,
    }

    summary_path = orig.results_audits / "d10_final_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 12. Output manifest
    output_files = [
        env_path,
        raw_path,
        ds_path,
        sc_path,
        part_path,
        alg_path,
        exp_path,
        stat_path,
        fig_path,
        tbl_path,
        claim_path,
        port_path,
        disc_path,
        summary_path,
        *corr_t09_paths,
    ]
    out_manifest = {
        "phase": "D10",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_status": summary["overall_status"],
        "artifacts": [
            {
                "path": p.relative_to(original_root).as_posix(),
                "sha256": sha256_file(p).upper(),
                "size_bytes": p.stat().st_size,
            }
            for p in output_files
            if p.is_file()
        ],
    }
    out_manifest_path = orig.data_manifests / "d10_output_manifest.json"
    out_manifest_path.write_text(json.dumps(out_manifest, indent=2), encoding="utf-8")

    logger.info(
        "Phase D10 verification finished: status=%s duration=%.2fs",
        summary["overall_status"],
        elapsed,
    )
    return summary
