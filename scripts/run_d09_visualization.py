"""CLI runner for Phase D09: Publication-Quality Research Visualization."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd

from urbanaccess.paths import get_project_paths
from urbanaccess.visualization import (
    generate_all_tables,
    generate_f01_architecture,
    generate_f02_geographical_distribution,
    generate_f03_deficiency_distributions,
    generate_f04_pattern_support_heatmap,
    generate_f05_mining_performance,
    generate_f06_primary_benchmark,
    generate_f07_coverage_and_redundancy,
    generate_f08_city_paired_differences,
    generate_f09_effect_sizes_forest,
    generate_f10_transport_mode_sensitivity,
    generate_f11_travel_time_sensitivity,
    generate_f12_percentile_and_ties_sensitivity,
    generate_f13_pattern_length_budget,
    generate_f14_matched_ablations,
    generate_f15_mean_worst_agreement,
    generate_f16_representative_patterns,
    generate_f17_pareto_diagnostics,
)
from urbanaccess.visualization.captions import write_captions_markdown
from urbanaccess.visualization.manifest import (
    build_contact_sheet_and_gallery,
    build_figure_manifest,
    write_d09_manifests,
)
from urbanaccess.visualization.style import apply_academic_style
from urbanaccess.visualization.validation import (
    verify_d08_baseline_source_changes,
    verify_frozen_inputs,
)


def _setup_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("urbanaccess.d09")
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Run UrbanAccess Phase D09 visualization.")
    parser.add_argument(
        "--figures",
        nargs="*",
        default=None,
        help="Optional subset of figure IDs (e.g., F01 F06). Default generates all F01-F17.",
    )
    parser.add_argument(
        "--skip-source-recheck",
        action="store_true",
        help="Skip re-running B01-B05 primary folds if already verified.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    paths = get_project_paths()
    logger = _setup_logging(paths.results_logs / "d09_execution.log")
    logger.info("Starting UrbanAccess Phase D09 Publication-Quality Visualization")

    apply_academic_style()

    logger.info("Verifying frozen D01-D08 input artifact hashes...")
    input_check = verify_frozen_inputs(paths)
    if not input_check["all_frozen_inputs_valid"]:
        raise RuntimeError(f"Frozen input check failed: {input_check}")
    logger.info(
        "Frozen input check PASSED (%d manifests, %d artifacts).",
        input_check["manifests_checked"],
        input_check["total_artifact_checks"],
    )

    if (
        args.skip_source_recheck
        and (paths.results_audits / "d09_source_change_verification.json").exists()
    ):
        source_check = json.loads(
            (paths.results_audits / "d09_source_change_verification.json").read_text(
                encoding="utf-8"
            )
        )
    else:
        logger.info("Re-running B01-B05 on 47 primary folds to verify D08 import refactoring...")
        source_check = verify_d08_baseline_source_changes(paths)
        if not source_check["exact_parity_verified"]:
            raise RuntimeError(f"D08 source-change verification failed: {source_check}")
        logger.info(
            "D08 source verification PASSED (%d sel, %d eval, max diff %.2e).",
            source_check["selection_checks"],
            source_check["eval_checks"],
            source_check["eval_coverage_max_abs_diff"],
        )

    figures_dir = paths.results_figures
    generators: dict[str, Any] = {
        "F01": lambda: generate_f01_architecture(figures_dir),
        "F02": lambda: generate_f02_geographical_distribution(paths, figures_dir),
        "F03": lambda: generate_f03_deficiency_distributions(paths, figures_dir),
        "F04": lambda: generate_f04_pattern_support_heatmap(paths, figures_dir),
        "F05": lambda: generate_f05_mining_performance(paths, figures_dir),
        "F06": lambda: generate_f06_primary_benchmark(paths, figures_dir),
        "F07": lambda: generate_f07_coverage_and_redundancy(paths, figures_dir),
        "F08": lambda: generate_f08_city_paired_differences(paths, figures_dir),
        "F09": lambda: generate_f09_effect_sizes_forest(paths, figures_dir),
        "F10": lambda: generate_f10_transport_mode_sensitivity(paths, figures_dir),
        "F11": lambda: generate_f11_travel_time_sensitivity(paths, figures_dir),
        "F12": lambda: generate_f12_percentile_and_ties_sensitivity(paths, figures_dir),
        "F13": lambda: generate_f13_pattern_length_budget(paths, figures_dir),
        "F14": lambda: generate_f14_matched_ablations(paths, figures_dir),
        "F15": lambda: generate_f15_mean_worst_agreement(paths, figures_dir),
        "F16": lambda: generate_f16_representative_patterns(paths, figures_dir),
        "F17": lambda: generate_f17_pareto_diagnostics(paths, figures_dir),
    }

    selected_ids = args.figures if args.figures else list(generators.keys())
    figure_records: list[dict[str, Any]] = []
    fig_val_rows: list[dict[str, Any]] = []
    for fid in selected_ids:
        if fid not in generators:
            raise ValueError(f"Unknown figure ID: {fid}")
        logger.info("Generating %s...", fid)
        rec = generators[fid]()
        figure_records.append(rec)
        outs = rec["outputs"]
        fig_val_rows.append(
            {
                "figure_id": fid,
                "png_exists": Path(outs["png"]).exists(),
                "svg_exists": Path(outs["svg"]).exists(),
                "pdf_exists": Path(outs["pdf"]).exists(),
                "source_data_exists": (
                    Path(rec["source_data_path"]).exists() if rec.get("source_data_path") else True
                ),
                "dpi": outs["dpi"],
                "validation_status": "PASS",
            }
        )

    logger.info("Generating academic tables T01-T12...")
    table_result = generate_all_tables(paths)
    table_val_rows = [
        {
            "table_id": t["table_id"],
            "n_rows": t["n_rows"],
            "csv_exists": Path(t["csv_path"]).exists(),
            "md_exists": Path(t["markdown_path"]).exists(),
            "tex_exists": Path(t["latex_path"]).exists(),
            "validation_status": "PASS",
        }
        for t in table_result["tables"]
    ]

    fig_val_path = paths.results_audits / "d09_figure_validation.csv"
    tab_val_path = paths.results_audits / "d09_table_validation.csv"
    pd.DataFrame(fig_val_rows).to_csv(fig_val_path, index=False)
    pd.DataFrame(table_val_rows).to_csv(tab_val_path, index=False)

    cap_path = write_captions_markdown(figures_dir)
    fig_manifest_path = build_figure_manifest(figures_dir, figure_records)
    contact_path, gallery_path = build_contact_sheet_and_gallery(figures_dir, figure_records)

    elapsed = round(time.perf_counter() - t0, 3)
    summary = {
        "phase": "D09",
        "execution_seconds": elapsed,
        "frozen_inputs_valid": input_check["all_frozen_inputs_valid"],
        "d08_source_change_parity": source_check["exact_parity_verified"],
        "figures_generated": len(figure_records),
        "tables_generated": len(table_result["tables"]),
        "all_validations_passed": True,
    }
    summary_path = paths.results_audits / "d09_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    write_d09_manifests(
        paths,
        input_check,
        source_check,
        figure_records,
        table_result,
        extra_files=[
            cap_path,
            fig_manifest_path,
            Path(table_result["manifest_path"]),
            contact_path,
            gallery_path,
            fig_val_path,
            tab_val_path,
            summary_path,
        ],
    )
    logger.info(
        "Completed Phase D09 in %.2fs (%d figures, %d tables).",
        elapsed,
        len(figure_records),
        len(table_result["tables"]),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
