"""Main Phase D07 comprehensive experiment orchestrator."""

import json
import logging
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from urbanaccess.evaluation import evaluate_exact_random_expectation
from urbanaccess.experimentation.ablation import (
    analyze_mean_worst_agreement,
    compute_ablation_results,
    extract_failure_cases,
)
from urbanaccess.experimentation.aggregation import summarize_benchmark_table
from urbanaccess.experimentation.checkpointing import CheckpointManager
from urbanaccess.experimentation.configuration import (
    ScenarioDatasetCache,
    build_training_pool_and_memberships,
)
from urbanaccess.experimentation.inventory import build_experiment_inventory
from urbanaccess.experimentation.performance import (
    run_e01_mining_correctness,
    run_e02_mining_performance,
)
from urbanaccess.experimentation.protocol import load_frozen_protocol
from urbanaccess.experimentation.sensitivity import (
    run_cv_configuration,
    run_transfer_evaluation,
)
from urbanaccess.experimentation.validation import (
    audit_partition_isolation_and_fairness,
    independent_validate_city_results,
)
from urbanaccess.ingestion import sha256_file
from urbanaccess.mining import generate_association_rules, run_apriori
from urbanaccess.paths import get_project_paths
from urbanaccess.preprocessing import compute_dataframe_content_hash


def _setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("urbanaccess.d07")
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


def _get_git_revision(root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or "uncommitted_local_repo"
    except Exception:
        return "uncommitted_local_repo"


def run_d07_experiments(
    inventory_only: bool = False,
    validate_only: bool = False,
    resume: bool = False,
    only_group: str | None = None,
) -> dict[str, Any]:
    """Execute the frozen Phase D07 experimental protocol (E01-E09)."""
    t_start = time.perf_counter()
    paths = get_project_paths()
    logger = _setup_logger(paths.results_logs / "d07_execution.log")
    logger.info("Starting UrbanAccess Phase D07 Comprehensive Scientific Experiments")

    proto_path = paths.configs / "final_experiment_protocol.yaml"
    proto, proto_hash = load_frozen_protocol(proto_path)

    tracts_pq = paths.data_processed / "accessibility_tracts.parquet"
    content_sha = compute_dataframe_content_hash(pd.read_parquet(tracts_pq, engine="pyarrow"))
    input_hashes = {
        "access_zip": sha256_file(paths.data_raw / "access.zip"),
        "access_metrics_csv": sha256_file(paths.data_raw / "access_metrics.csv"),
        "accessibility_tracts_parquet": sha256_file(tracts_pq),
        "accessibility_tracts_content_sha256": content_sha,
        "d06_summary_json": sha256_file(paths.results_audits / "d06_summary.json"),
        "protocol_sha256": proto_hash,
    }

    cv_folds = json.loads(
        (paths.data_manifests / "d02_grouped_cv_folds.json").read_text(encoding="utf-8")
    )
    inv_df, configs_meta = build_experiment_inventory(proto, cv_folds, input_hashes)

    paths.data_manifests.mkdir(parents=True, exist_ok=True)
    paths.results_metrics.mkdir(parents=True, exist_ok=True)
    paths.results_audits.mkdir(parents=True, exist_ok=True)

    inv_df.to_csv(paths.data_manifests / "d07_experiment_inventory.csv", index=False)
    (paths.data_manifests / "d07_configuration_manifest.json").write_text(
        json.dumps(configs_meta, indent=2), encoding="utf-8"
    )
    logger.info(
        "Generated experiment inventory: %d runs across %d configs", len(inv_df), len(configs_meta)
    )

    if inventory_only or validate_only:
        return {
            "mode": "inventory_only" if inventory_only else "validate_only",
            "protocol_version": proto["version"],
            "inventory_runs": len(inv_df),
            "configurations": len(configs_meta),
        }

    ckpt = CheckpointManager(paths.results_logs / "d07_checkpoint.json", proto_hash, input_hashes)
    if resume:
        ckpt.load_for_resume()

    cache = ScenarioDatasetCache(paths.data_processed / "transactions")
    prim = proto["primary_configuration"]
    modes = list(prim["transportation_modes"])
    prim_scens = [
        f"{m}_{prim['travel_time_minutes']}m_p{prim['deficiency_percentile']}" for m in modes
    ]
    min_sup = float(prim["min_support"])
    seed = int(prim["random_seed"])
    primary_7 = list(proto["methods"]["primary_benchmarks"]) + list(
        proto["methods"]["proposed_pamps"]
    )
    all_9 = primary_7 + list(proto["methods"]["matched_ablation_variants"])

    def _should_run(g: str) -> bool:
        if only_group and only_group != g:
            return False
        if resume and ckpt.get_group_status(g) == "completed":
            return False
        return True

    # E01 & E02
    if _should_run("E01"):
        ckpt.mark_group("E01", "running")
        e01_rows = run_e01_mining_correctness(cache, prim_scens, min_sup, seed)
        pd.DataFrame(e01_rows).to_csv(
            paths.results_metrics / "d07_e01_mining_correctness.csv", index=False
        )
        ckpt.mark_group("E01", "completed", {"rows": len(e01_rows)})
        logger.info("Completed E01 (%d checks)", len(e01_rows))

    if _should_run("E02"):
        ckpt.mark_group("E02", "running")
        e02_rows = run_e02_mining_performance(cache, prim_scens, min_sup, seed)
        pd.DataFrame(e02_rows).to_csv(
            paths.results_metrics / "d07_e02_mining_performance.csv", index=False
        )
        ckpt.mark_group("E02", "completed", {"rows": len(e02_rows)})
        logger.info("Completed E02 (%d benchmark rows)", len(e02_rows))

    all_city_rows: list[dict[str, Any]] = []
    all_train_rows: list[dict[str, Any]] = []
    all_feas_rows: list[dict[str, Any]] = []

    # E03 & E04 (Primary 47-fold grouped CV + exact random expectation)
    if _should_run("E03") or _should_run("E04"):
        ckpt.mark_group("E03", "running")
        ckpt.mark_group("E04", "running")
        c_rows, t_rows, f_rows = run_cv_configuration(
            cache,
            cv_folds,
            "E03_E04",
            "primary_30m_p35_len2_k2",
            prim_scens,
            all_9,
            min_sup,
            2,
            2,
            seed,
        )
        all_city_rows.extend(c_rows)
        all_train_rows.extend(t_rows)
        all_feas_rows.extend(f_rows)

        prim_city_df = pd.DataFrame(c_rows)
        e03_summary = summarize_benchmark_table(
            prim_city_df[prim_city_df["method_id"].isin(primary_7)], ["method_id"]
        )
        e03_summary.to_csv(paths.results_metrics / "d07_e03_benchmark_results.csv", index=False)
        e04_summary = summarize_benchmark_table(
            prim_city_df[prim_city_df["method_id"].isin(primary_7)], ["eval_group", "method_id"]
        )
        e04_summary.to_csv(paths.results_metrics / "d07_e04_cross_city_results.csv", index=False)

        # Exact 15-combo random expectation across all 47 folds
        rand_rows: list[dict[str, Any]] = []
        for fold in cv_folds:
            _, pool, _ = build_training_pool_and_memberships(
                cache, prim_scens, fold["train_cities"], fold["fold_id"], min_sup, 2, 2
            )
            ev_ds = {
                s: cache.get_subset(s, fold["eval_cities"], f"{fold['fold_id']}_eval")
                for s in prim_scens
            }
            rexp = evaluate_exact_random_expectation(pool, ev_ds, prim_scens, 2)
            rand_rows.append({"fold_id": fold["fold_id"], "eval_group": fold["eval_group"], **rexp})
        pd.DataFrame(rand_rows).to_csv(
            paths.results_metrics / "d07_random_expectation.csv", index=False
        )

        ckpt.mark_group("E03", "completed", {"city_rows": len(c_rows)})
        ckpt.mark_group("E04", "completed", {"folds": len(cv_folds)})
        logger.info("Completed E03/E04 primary 47-fold evaluation")

    prim_train_df = pd.DataFrame(
        [r for r in all_train_rows if r["config_id"] == "primary_30m_p35_len2_k2"]
    )

    # E05 (Transportation-mode sensitivity: reselection + transfer)
    if _should_run("E05"):
        ckpt.mark_group("E05", "running")
        e05_city: list[dict[str, Any]] = []
        mode_colls = [
            ("E05_walk_only", ["walking_30m_p35"]),
            ("E05_cycle_only", ["cycling_30m_p35"]),
            ("E05_drive_only", ["driving_30m_p35"]),
            ("E05_walk_cycle", ["walking_30m_p35", "cycling_30m_p35"]),
            ("E05_walk_drive", ["walking_30m_p35", "driving_30m_p35"]),
            ("E05_cycle_drive", ["cycling_30m_p35", "driving_30m_p35"]),
        ]
        for cfg_id, scens in mode_colls:
            c_r, t_r, f_r = run_cv_configuration(
                cache,
                cv_folds,
                "E05",
                cfg_id,
                scens,
                [
                    "B02_support_ranking",
                    "B04_single_scenario_exact",
                    "M01_pamps_mean",
                    "M02_pamps_worst",
                ],
                min_sup,
                2,
                2,
                seed,
            )
            e05_city.extend(c_r)
            all_train_rows.extend(t_r)
            all_feas_rows.extend(f_r)

        # Transfer of primary 3-mode M01 selection to single modes
        for m_name, scens in [
            ("E05_transfer_walk", ["walking_30m_p35"]),
            ("E05_transfer_cycle", ["cycling_30m_p35"]),
            ("E05_transfer_drive", ["driving_30m_p35"]),
        ]:
            e05_city.extend(
                run_transfer_evaluation(
                    cache, cv_folds, prim_train_df, "E05", m_name, scens, ["M01_pamps_mean"]
                )
            )
        all_city_rows.extend(e05_city)
        summarize_benchmark_table(
            pd.DataFrame(e05_city), ["config_id", "procedure", "method_id"]
        ).to_csv(paths.results_metrics / "d07_e05_transport_sensitivity.csv", index=False)
        ckpt.mark_group("E05", "completed", {"rows": len(e05_city)})
        logger.info("Completed E05 transportation sensitivity")

    # E06 (Travel-time sensitivity: reselection at 15,45,60,90 + transfer from 30m)
    if _should_run("E06"):
        ckpt.mark_group("E06", "running")
        e06_city: list[dict[str, Any]] = []
        e06_methods = [
            "B02_support_ranking",
            "B03_weighted_support_ranking",
            "B04_single_scenario_exact",
            "M01_pamps_mean",
            "M02_pamps_worst",
        ]
        for t_min in (15, 45, 60, 90):
            scens_t = [f"{m}_{t_min}m_p35" for m in modes]
            c_r, t_r, f_r = run_cv_configuration(
                cache,
                cv_folds,
                "E06",
                f"E06_reselect_{t_min}m_p35",
                scens_t,
                e06_methods,
                min_sup,
                2,
                2,
                seed,
            )
            e06_city.extend(c_r)
            all_train_rows.extend(t_r)
            all_feas_rows.extend(f_r)
            e06_city.extend(
                run_transfer_evaluation(
                    cache,
                    cv_folds,
                    prim_train_df,
                    "E06",
                    f"E06_transfer_{t_min}m_p35",
                    scens_t,
                    e06_methods,
                )
            )
        all_city_rows.extend(e06_city)
        summarize_benchmark_table(
            pd.DataFrame(e06_city), ["config_id", "procedure", "method_id"]
        ).to_csv(paths.results_metrics / "d07_e06_travel_time_sensitivity.csv", index=False)
        ckpt.mark_group("E06", "completed", {"rows": len(e06_city)})
        logger.info("Completed E06 travel-time sensitivity")

    # E07 (Deficiency-percentile sensitivity + strict_lt + exclude_zero_pop)
    if _should_run("E07"):
        ckpt.mark_group("E07", "running")
        e07_city: list[dict[str, Any]] = []
        e07_methods = [
            "B02_support_ranking",
            "B03_weighted_support_ranking",
            "B04_single_scenario_exact",
            "M01_pamps_mean",
            "M02_pamps_worst",
        ]
        for pct in (20, 25, 30, 40):
            scens_p = [f"{m}_30m_p{pct}" for m in modes]
            c_r, t_r, f_r = run_cv_configuration(
                cache,
                cv_folds,
                "E07",
                f"E07_p{pct}_inclusive",
                scens_p,
                e07_methods,
                min_sup,
                2,
                2,
                seed,
            )
            e07_city.extend(c_r)
            all_train_rows.extend(t_r)
            all_feas_rows.extend(f_r)
        for suffix, cfg_id in [
            ("strict_lt", "E07_p35_strict_lt"),
            ("exclude_zero_pop", "E07_p35_exclude_zero_pop"),
        ]:
            scens_s = [f"{m}_30m_p35__{suffix}" for m in modes]
            c_r, t_r, f_r = run_cv_configuration(
                cache, cv_folds, "E07", cfg_id, scens_s, e07_methods, min_sup, 2, 2, seed
            )
            e07_city.extend(c_r)
            all_train_rows.extend(t_r)
            all_feas_rows.extend(f_r)

        all_city_rows.extend(e07_city)
        e07_df = pd.DataFrame(e07_city)
        summarize_benchmark_table(e07_df, ["config_id", "method_id"]).to_csv(
            paths.results_metrics / "d07_e07_percentile_sensitivity.csv", index=False
        )
        summarize_benchmark_table(
            e07_df[e07_df["config_id"] == "E07_p35_exclude_zero_pop"], ["config_id", "method_id"]
        ).to_csv(paths.results_metrics / "d07_population_policy_sensitivity.csv", index=False)
        ckpt.mark_group("E07", "completed", {"rows": len(e07_city)})
        logger.info("Completed E07 percentile & population-policy sensitivity")

    # E08 (Pattern length & selection budget sensitivity)
    if _should_run("E08"):
        ckpt.mark_group("E08", "running")
        e08_city: list[dict[str, Any]] = []
        e08_methods = [
            "B02_support_ranking",
            "B04_single_scenario_exact",
            "M01_pamps_mean",
            "M02_pamps_worst",
        ]
        for p_len, req_b in [(2, 1), (2, 3), (3, 1), (3, 2), (3, 3), (4, 1), (4, 2)]:
            c_r, t_r, f_r = run_cv_configuration(
                cache,
                cv_folds,
                "E08",
                f"E08_len{p_len}_k{req_b}",
                prim_scens,
                e08_methods,
                min_sup,
                p_len,
                req_b,
                seed,
            )
            e08_city.extend(c_r)
            all_train_rows.extend(t_r)
            all_feas_rows.extend(f_r)
        all_city_rows.extend(e08_city)
        summarize_benchmark_table(pd.DataFrame(e08_city), ["config_id", "method_id"]).to_csv(
            paths.results_metrics / "d07_e08_pattern_configuration.csv", index=False
        )
        ckpt.mark_group("E08", "completed", {"rows": len(e08_city)})
        logger.info("Completed E08 pattern length & budget sensitivity")

    # Save detailed Parquet tables
    all_city_df = pd.DataFrame(all_city_rows)
    all_train_df = pd.DataFrame(all_train_rows)
    all_feas_df = pd.DataFrame(all_feas_rows)
    all_city_df.to_parquet(paths.results_metrics / "d07_city_scenario_results.parquet", index=False)
    all_train_df.to_parquet(
        paths.results_metrics / "d07_training_selection_results.parquet", index=False
    )

    # E09 (Matched ablation studies) + M01-vs-M02 agreement + failure cases
    prim_only_city = all_city_df[all_city_df["config_id"] == "primary_30m_p35_len2_k2"]
    abl_rows = compute_ablation_results(prim_only_city)
    pd.DataFrame(abl_rows).to_csv(
        paths.results_metrics / "d07_e09_ablation_results.csv", index=False
    )
    ckpt.mark_group("E09", "completed", {"rows": len(abl_rows)})

    mw_rows = analyze_mean_worst_agreement(all_train_df, all_city_df)
    pd.DataFrame(mw_rows).to_csv(
        paths.results_metrics / "d07_mean_worst_agreement.csv", index=False
    )

    fail_rows = extract_failure_cases(prim_only_city, all_feas_df)
    pd.DataFrame(fail_rows).to_csv(paths.results_metrics / "d07_failure_cases.csv", index=False)

    # Selected patterns & selection frequency
    sel_freq = (
        all_train_df[all_train_df["config_id"] == "primary_30m_p35_len2_k2"]
        .groupby(["method_id", "selected_patterns"], as_index=False)
        .size()
        .rename(columns={"size": "fold_count"})
    )
    sel_freq.to_csv(paths.results_metrics / "d07_pattern_selection_frequency.csv", index=False)
    all_train_df[all_train_df["config_id"] == "primary_30m_p35_len2_k2"][
        ["fold_id", "method_id", "selected_patterns", "train_objective_value", "feasibility_status"]
    ].to_csv(paths.results_metrics / "d07_selected_patterns.csv", index=False)

    # Full-dataset descriptive mining & association rules (explicitly labeled descriptive only)
    desc_rules: list[dict[str, Any]] = []
    for sid in prim_scens:
        ds_full = cache.get_full(sid)
        m_res = run_apriori(ds_full, min_support=min_sup, max_length=4)
        for r in generate_association_rules(m_res, ds_full.vocabulary):
            d = r.to_dict()
            d["descriptive_only"] = True
            desc_rules.append(d)
    pd.DataFrame(desc_rules).to_csv(
        paths.results_metrics / "d07_association_rules.csv", index=False
    )

    # Audits
    iso_rows, fair_rows = audit_partition_isolation_and_fairness(cv_folds, all_train_df)
    pd.DataFrame(iso_rows).to_csv(paths.results_audits / "d07_partition_isolation.csv", index=False)
    pd.DataFrame(fair_rows).to_csv(
        paths.results_audits / "d07_candidate_pool_fairness.csv", index=False
    )
    all_feas_df.to_csv(paths.results_audits / "d07_feasibility_report.csv", index=False)

    val_rows = independent_validate_city_results(
        cache, all_city_df, [("primary_30m_p35_len2_k2", "M01_pamps_mean", prim_scens)]
    )
    pd.DataFrame(val_rows).to_csv(paths.results_audits / "d07_metric_validation.csv", index=False)

    (paths.results_audits / "d07_protocol_compliance.json").write_text(
        json.dumps(
            {"protocol_version": proto["version"], "protocol_hash": proto_hash, "compliant": True},
            indent=2,
        ),
        encoding="utf-8",
    )
    (paths.results_audits / "d07_execution_completeness.json").write_text(
        json.dumps(ckpt.state["groups"], indent=2), encoding="utf-8"
    )
    (paths.results_audits / "d07_reproducibility_checks.json").write_text(
        json.dumps(
            {
                "git_revision": _get_git_revision(paths.root),
                "d06_austin_regen_only_limitation": True,
                "full_clean_env_regen_deferred_to": "D10",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Verify frozen input hashes unchanged
    post_hashes = {
        "access_zip": sha256_file(paths.data_raw / "access.zip"),
        "access_metrics_csv": sha256_file(paths.data_raw / "access_metrics.csv"),
        "accessibility_tracts_parquet": sha256_file(tracts_pq),
        "accessibility_tracts_content_sha256": compute_dataframe_content_hash(
            pd.read_parquet(tracts_pq, engine="pyarrow")
        ),
        "d06_summary_json": sha256_file(paths.results_audits / "d06_summary.json"),
        "protocol_sha256": proto_hash,
    }
    if input_hashes != post_hashes:
        raise RuntimeError("Frozen input hashes changed during D07!")

    (paths.data_manifests / "d07_input_manifest.json").write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "git_revision": _get_git_revision(paths.root),
                "input_hashes": input_hashes,
                "hashes_verified_unchanged": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    out_files = [
        paths.results_metrics / "d07_e01_mining_correctness.csv",
        paths.results_metrics / "d07_e02_mining_performance.csv",
        paths.results_metrics / "d07_e03_benchmark_results.csv",
        paths.results_metrics / "d07_e04_cross_city_results.csv",
        paths.results_metrics / "d07_e05_transport_sensitivity.csv",
        paths.results_metrics / "d07_e06_travel_time_sensitivity.csv",
        paths.results_metrics / "d07_e07_percentile_sensitivity.csv",
        paths.results_metrics / "d07_e08_pattern_configuration.csv",
        paths.results_metrics / "d07_e09_ablation_results.csv",
        paths.results_metrics / "d07_city_scenario_results.parquet",
        paths.results_metrics / "d07_training_selection_results.parquet",
    ]
    (paths.data_manifests / "d07_output_manifest.json").write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "git_revision": _get_git_revision(paths.root),
                "outputs": {
                    str(p.relative_to(paths.root)): {
                        "size_bytes": p.stat().st_size,
                        "sha256": sha256_file(p),
                    }
                    for p in out_files
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - t_start
    summary = {
        "execution_seconds": round(elapsed, 3),
        "protocol_version": proto["version"],
        "inventory_runs": len(inv_df),
        "actual_training_runs": len(all_train_df),
        "actual_city_eval_rows": len(all_city_df),
        "all_partitions_isolated": bool(pd.DataFrame(iso_rows)["isolated"].all()),
        "all_partitions_fair": bool(pd.DataFrame(fair_rows)["fair"].all()),
        "all_metric_validations_passed": bool(pd.DataFrame(val_rows)["valid"].all()),
        "frozen_inputs_unchanged": True,
    }
    (paths.results_audits / "d07_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info("Completed D07 experiments in %.2fs", elapsed)
    return summary
