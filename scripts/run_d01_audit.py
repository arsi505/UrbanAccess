"""Run the complete UrbanAccess Phase D01 dataset acquisition and integrity audit."""

import json
import logging
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from urbanaccess.config import load_all_configs
from urbanaccess.ingestion import (
    audit_accessibility_statistics,
    audit_city_duplicates_and_conflicts,
    audit_city_schema,
    audit_cross_city_overlap,
    audit_percentile_ties,
    audit_population_integrity,
    audit_threshold_consistency,
    build_city_inventory_row,
    build_required_metric_mapping,
    classify_city_eligibility,
    list_city_members,
    load_and_audit_metric_catalog,
    open_city_csv_stream,
    reconcile_preliminary_findings,
    sha256_file,
    validate_zip_archive,
)
from urbanaccess.paths import get_project_paths


def setup_logging(log_path: Path) -> logging.Logger:
    """Configure deterministic file and console logging for D01."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("urbanaccess.d01")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def run_d01_audit() -> dict[str, Any]:
    """Execute the full D01 integrity audit across all source urban areas."""
    start_time = time.perf_counter()
    tracemalloc.start()

    paths = get_project_paths()
    configs = load_all_configs(paths.configs)
    data_cfg = configs["data"]

    log_path = paths.results_logs / "d01_execution.log"
    logger = setup_logging(log_path)
    logger.info("Starting UrbanAccess Phase D01 Dataset Acquisition and Integrity Audit")

    archive_path = paths.root / data_cfg["dataset"]["raw_archive"]
    metrics_path = paths.root / data_cfg["dataset"]["metrics_dictionary"]

    # 1. Verify raw artifacts & hashes
    archive_sha256 = sha256_file(archive_path)
    metrics_sha256 = sha256_file(metrics_path)
    archive_validation = validate_zip_archive(archive_path)
    logger.info("Archive SHA-256: %s (%d bytes)", archive_sha256, archive_path.stat().st_size)
    logger.info("Metrics SHA-256: %s (%d bytes)", metrics_sha256, metrics_path.stat().st_size)
    logger.info("Archive integrity valid: %s", archive_validation["is_valid"])

    if not archive_validation["is_valid"]:
        raise RuntimeError(f"Archive integrity validation failed: {archive_validation}")

    raw_manifest = {
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": data_cfg["dataset"],
        "provenance": {
            "paper_title": (
                "Spatial Access of America: Multiple indicators of accessibility to opportunities"
            ),
            "authors": ["Rajat Verma", "Shagun Mittal", "Satish V. Ukkusuri"],
            "journal": "Scientific Data, 12, Article 1223 (2025)",
            "paper_doi": "10.1038/s41597-025-05440-8",
            "dataset_doi": "10.6084/m9.figshare.28330463",
            "license": "CC BY (Creative Commons Attribution)",
            "verified_date": "2026-12-15",
        },
        "files": {
            "access_zip": {
                "path": str(archive_path.relative_to(paths.root)),
                "size_bytes": archive_path.stat().st_size,
                "sha256": archive_sha256,
                "integrity": archive_validation,
            },
            "access_metrics_csv": {
                "path": str(metrics_path.relative_to(paths.root)),
                "size_bytes": metrics_path.stat().st_size,
                "sha256": metrics_sha256,
            },
        },
    }

    # 2. Metric catalog & mapping
    catalog_df, catalog_summary = load_and_audit_metric_catalog(metrics_path)
    mapping = build_required_metric_mapping(
        catalog_df,
        measure="Contour",
        categories=data_cfg["spatial"]["service_categories"],
        modes=data_cfg["scenarios"]["transportation_modes"],
        thresholds_minutes=data_cfg["scenarios"]["sensitivity_travel_times_minutes"],
    )
    catalog_fields = set(catalog_df["field"].tolist())
    required_fields = mapping["fields"]
    logger.info(
        "Parsed metric catalog: %d definitions; mapped %d/%d required Contour POI fields",
        catalog_summary["total_definitions"],
        mapping["verified_count"],
        mapping["expected_count"],
    )

    # 3. Stream city-by-city audit
    members = list_city_members(archive_path)
    logger.info("Auditing %d city members sequentially", len(members))

    inventory_rows: list[dict[str, Any]] = []
    schema_rows: list[dict[str, Any]] = []
    availability_rows: list[dict[str, Any]] = []
    population_rows: list[dict[str, Any]] = []
    accessibility_stats_rows: list[dict[str, Any]] = []
    missing_values_rows: list[dict[str, Any]] = []
    duplicate_rows: list[dict[str, Any]] = []
    conflict_rows: list[dict[str, Any]] = []
    threshold_consistency_rows: list[dict[str, Any]] = []
    percentile_ties_rows: list[dict[str, Any]] = []

    city_tract_records: dict[str, pd.DataFrame] = {}
    city_availability_map: dict[str, dict[str, bool]] = {}
    reference_columns: list[str] | None = None
    failed_cities: list[dict[str, str]] = []

    for idx, member in enumerate(members, start=1):
        try:
            with open_city_csv_stream(archive_path, member.member_name) as stream:
                df = pd.read_csv(stream, dtype=str, low_memory=False)
            raw_cols = list(df.columns)
            if reference_columns is None:
                reference_columns = raw_cols

            schema_rec, avail = audit_city_schema(
                member.city_id,
                df,
                raw_cols,
                catalog_fields,
                required_fields,
                reference_columns,
            )
            schema_rows.append(schema_rec)
            city_availability_map[member.city_id] = avail
            availability_rows.append({"city_id": member.city_id, **avail})

            inv_row = build_city_inventory_row(member, df, schema_rec)
            inventory_rows.append(inv_row)

            tracts = df[df["level"] == "Tract"].copy() if "level" in df.columns else df.iloc[0:0]
            pop_row = audit_population_integrity(member.city_id, tracts)
            population_rows.append(pop_row)

            acc_stats, miss_rows = audit_accessibility_statistics(
                member.city_id, tracts, required_fields
            )
            accessibility_stats_rows.extend(acc_stats)
            missing_values_rows.extend(miss_rows)

            thresh_rows = audit_threshold_consistency(
                member.city_id, tracts, mapping["mappings"]
            )
            threshold_consistency_rows.extend(thresh_rows)

            tie_rows = audit_percentile_ties(member.city_id, tracts, mapping["mappings"])
            percentile_ties_rows.extend(tie_rows)

            dup_sum, conf_examples = audit_city_duplicates_and_conflicts(
                member.city_id, tracts, required_fields
            )
            duplicate_rows.append(dup_sum)
            conflict_rows.extend(conf_examples)

            # Retain only lightweight geoid + popu for cross-city overlap analysis
            light_tracts = tracts[["geoid"]].copy()
            light_tracts["popu"] = pd.to_numeric(tracts["popu"], errors="coerce")
            city_tract_records[member.city_id] = light_tracts

            if idx % 10 == 0 or idx == len(members):
                logger.info("Audited %d/%d cities (latest: %s)", idx, len(members), member.city_id)

        except Exception as exc:
            logger.exception("Failed auditing city %s", member.city_id)
            failed_cities.append({"city_id": member.city_id, "error": str(exc)})

    # 4. Cross-city overlap
    overlap_rows, overlap_matrix, overlap_summary = audit_cross_city_overlap(city_tract_records)
    logger.info(
        "Cross-city overlap: %d shared GEOIDs across %d city pairs (%d multi-city components)",
        overlap_summary["shared_geoids_across_cities"],
        overlap_summary["overlapping_city_pairs"],
        len(overlap_summary["multi_city_overlap_components"]),
    )

    # 5. Eligibility classification
    inv_map = {r["city_id"]: r for r in inventory_rows}
    schema_map = {r["city_id"]: r for r in schema_rows}
    pop_map = {r["city_id"]: r for r in population_rows}
    dup_map = {r["city_id"]: r for r in duplicate_rows}

    eligibility_rows = [
        classify_city_eligibility(
            city_id=c,
            inventory_row=inv_map[c],
            schema_row=schema_map[c],
            pop_row=pop_map[c],
            dup_row=dup_map[c],
            availability=city_availability_map[c],
            mapping_rows=mapping["mappings"],
            overlap_components=overlap_summary["multi_city_overlap_components"],
        )
        for c in sorted(inv_map.keys())
    ]

    inventory_df = pd.DataFrame(inventory_rows)
    dup_df = pd.DataFrame(duplicate_rows)
    eligibility_df = pd.DataFrame(eligibility_rows)

    reconciliation_rows = reconcile_preliminary_findings(
        inventory_df, dup_df, eligibility_df, overlap_summary
    )

    # 6. Write all manifest and audit outputs deterministically
    paths.data_manifests.mkdir(parents=True, exist_ok=True)
    paths.results_audits.mkdir(parents=True, exist_ok=True)

    (paths.data_manifests / "raw_data_manifest.json").write_text(
        json.dumps(raw_manifest, indent=2), encoding="utf-8"
    )
    catalog_df.to_csv(paths.data_manifests / "metric_catalog.csv", index=False)
    (paths.data_manifests / "metric_mapping.json").write_text(
        json.dumps(mapping, indent=2), encoding="utf-8"
    )
    inventory_df.to_csv(paths.data_manifests / "city_inventory.csv", index=False)
    eligibility_df.to_csv(paths.data_manifests / "eligibility_manifest.csv", index=False)

    pd.DataFrame(schema_rows).to_csv(paths.results_audits / "d01_schema_audit.csv", index=False)
    pd.DataFrame(availability_rows).to_csv(
        paths.results_audits / "d01_metric_availability.csv", index=False
    )
    pd.DataFrame(population_rows).to_csv(
        paths.results_audits / "d01_population_audit.csv", index=False
    )
    pd.DataFrame(accessibility_stats_rows).to_csv(
        paths.results_audits / "d01_accessibility_statistics.csv", index=False
    )
    pd.DataFrame(missing_values_rows).to_csv(
        paths.results_audits / "d01_missing_values.csv", index=False
    )
    dup_df.to_csv(paths.results_audits / "d01_duplicate_records.csv", index=False)
    pd.DataFrame(conflict_rows).to_csv(
        paths.results_audits / "d01_conflicting_records.csv", index=False
    )
    pd.DataFrame(overlap_rows).to_csv(
        paths.results_audits / "d01_cross_city_overlap.csv", index=False
    )
    overlap_matrix.to_csv(paths.results_audits / "d01_overlap_matrix.csv", index=True)
    pd.DataFrame(threshold_consistency_rows).to_csv(
        paths.results_audits / "d01_threshold_consistency.csv", index=False
    )
    pd.DataFrame(percentile_ties_rows).to_csv(
        paths.results_audits / "d01_percentile_ties.csv", index=False
    )
    pd.DataFrame(reconciliation_rows).to_csv(
        paths.results_audits / "d01_preliminary_reconciliation.csv", index=False
    )

    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed_sec = time.perf_counter() - start_time

    # Post-audit hash verification
    post_archive_sha = sha256_file(archive_path)
    post_metrics_sha = sha256_file(metrics_path)
    if post_archive_sha != archive_sha256 or post_metrics_sha != metrics_sha256:
        raise RuntimeError("Raw input hashes changed during D01 audit!")

    summary = {
        "execution_seconds": round(elapsed_sec, 3),
        "peak_memory_mb": round(peak_mem / (1024 * 1024), 2),
        "cities_audited": len(inventory_rows),
        "cities_failed": len(failed_cities),
        "failed_cities": failed_cities,
        "raw_hashes_unchanged": True,
        "catalog_summary": catalog_summary,
        "overlap_summary": overlap_summary,
        "eligibility_counts": eligibility_df["overall_status"].value_counts().to_dict(),
        "total_tract_rows_sum": int(inventory_df["tract_count"].sum()),
        "sum_of_city_tract_populations": float(inventory_df["tract_population_sum"].sum()),
    }
    (paths.results_audits / "d01_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info(
        "Completed D01 audit in %.2fs (peak traced memory %.2f MB). Cities: %d audited, %d failed.",
        elapsed_sec,
        summary["peak_memory_mb"],
        summary["cities_audited"],
        summary["cities_failed"],
    )
    return summary


if __name__ == "__main__":
    run_d01_audit()
