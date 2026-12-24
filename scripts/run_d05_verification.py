"""Run the complete UrbanAccess Phase D05 PAMPS verification pipeline."""

import json
import logging
import statistics
import subprocess
import time
import tracemalloc
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from urbanaccess.baselines import (
    build_multi_scenario_memberships,
    compute_candidate_pool_hash,
    select_patterns,
)
from urbanaccess.config import load_all_configs, load_yaml_config
from urbanaccess.evaluation import mean_scenario_coverage, worst_case_scenario_coverage
from urbanaccess.ingestion import sha256_file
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
from urbanaccess.preprocessing import compute_dataframe_content_hash


def _setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("urbanaccess.d05")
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


def _make_syn_ds(txs: list[list[str]], pops: list[float], sid: str, part: str) -> Any:
    ds = build_transaction_dataset_from_lists(txs, scenario_id=sid, partition_id=part)
    return replace(
        ds,
        record_ids=tuple(f"r{i}" for i in range(len(txs))),
        city_ids=tuple("c0" for _ in range(len(txs))),
        geoids=tuple(f"01001000{i:03d}" for i in range(len(txs))),
        populations=tuple(pops),
    )


def _run_synthetic_fixtures() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # Fixture 1: M01 and M02 DISAGREE with identical tract populations across scenarios
    # pops = [10, 90, 40, 40] (total=180)
    # s1: r0:(G,H), r1:(G,E), r2:(E,S), r3:(H,S)
    # s2: r0:(G,H), r1:(),    r2:(E,S), r3:(H,S)
    # {G+E, E+S}: s1=130/180 (0.7222), s2=40/180 (0.2222) -> mean=0.4722, min=0.2222 (M01 wins)
    # {E+S, H+S}: s1=80/180  (0.4444), s2=80/180 (0.4444) -> mean=0.4444, min=0.4444 (M02 wins)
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
    ds_s1 = _make_syn_ds(txs_s1, [10.0, 90.0, 40.0, 40.0], "s1", "syn_disagree")
    ds_s2 = _make_syn_ds(txs_s2, [10.0, 90.0, 40.0, 40.0], "s2", "syn_disagree")
    pool1 = construct_candidate_pool([ds_s1, ds_s2], min_support=0.20, pattern_length=2)
    mems1 = build_multi_scenario_memberships({"s1": ds_s1, "s2": ds_s2}, pool1.candidates)
    m01_1 = select_pamps_mean(pool1, mems1, ["s1", "s2"], 2)
    m02_1 = select_pamps_worst(pool1, mems1, ["s1", "s2"], 2)
    oracle1 = run_independent_pamps_oracle({"s1": ds_s1, "s2": ds_s2}, pool1, ["s1", "s2"], 2)
    rows.append(
        {
            "fixture": "m01_m02_disagree_different_denominators",
            "m01_selected": " ; ".join(" + ".join(p) for p in m01_1.selected_patterns),
            "m02_selected": " ; ".join(" + ".join(p) for p in m02_1.selected_patterns),
            "m01_obj": m01_1.objective_value,
            "m02_obj": m02_1.objective_value,
            "oracle_agrees": (
                m01_1.selected_patterns == oracle1["m01_oracle_selected"]
                and m02_1.selected_patterns == oracle1["m02_oracle_selected"]
            ),
            "disagreed_as_expected": m01_1.selected_patterns != m02_1.selected_patterns,
        }
    )

    # Fixture 2: M01 and M02 AGREE + zero-pop tract + empty scenario coverage
    ds_a1 = _make_syn_ds(
        [["Grocery", "Healthcare"], ["Education", "Social support"], []],
        [50.0, 50.0, 0.0],
        "s1",
        "syn_agree",
    )
    ds_a2 = _make_syn_ds([[], [], []], [50.0, 50.0, 0.0], "s2", "syn_agree")
    pool2 = construct_candidate_pool([ds_a1, ds_a2], min_support=0.20, pattern_length=2)
    mems2 = build_multi_scenario_memberships({"s1": ds_a1, "s2": ds_a2}, pool2.candidates)
    m01_2 = select_pamps_mean(pool2, mems2, ["s1", "s2"], 2)
    m02_2 = select_pamps_worst(pool2, mems2, ["s1", "s2"], 2)
    oracle2 = run_independent_pamps_oracle({"s1": ds_a1, "s2": ds_a2}, pool2, ["s1", "s2"], 2)
    rows.append(
        {
            "fixture": "m01_m02_agree_zero_pop_empty_scenario",
            "m01_selected": " ; ".join(" + ".join(p) for p in m01_2.selected_patterns),
            "m02_selected": " ; ".join(" + ".join(p) for p in m02_2.selected_patterns),
            "m01_obj": m01_2.objective_value,
            "m02_obj": m02_2.objective_value,
            "oracle_agrees": (
                m01_2.selected_patterns == oracle2["m01_oracle_selected"]
                and m02_2.selected_patterns == oracle2["m02_oracle_selected"]
            ),
            "disagreed_as_expected": m01_2.selected_patterns == m02_2.selected_patterns,
        }
    )
    return rows


def run_d05_verification() -> dict[str, Any]:
    """Execute complete Phase D05 PAMPS verification pipeline."""
    t_start = time.perf_counter()
    paths = get_project_paths()
    configs = load_all_configs(paths.configs)
    pamps_cfg = load_yaml_config(paths.configs / "pamps_config.yaml")["pamps"]

    logger = _setup_logger(paths.results_logs / "d05_execution.log")
    logger.info("Starting UrbanAccess Phase D05 PAMPS Methodology Verification")

    # 1. Verify frozen hashes & D04 manifest
    tracts_pq = paths.data_processed / "accessibility_tracts.parquet"
    content_sha = compute_dataframe_content_hash(pd.read_parquet(tracts_pq, engine="pyarrow"))
    d04_out = json.loads(
        (paths.data_manifests / "d04_output_manifest.json").read_text(encoding="utf-8")
    )
    d04_mismatches = [
        p for p, m in d04_out["outputs"].items() if sha256_file(paths.root / p) != m["sha256"]
    ]
    pre_hashes = {
        "access_zip": sha256_file(paths.data_raw / "access.zip"),
        "access_metrics_csv": sha256_file(paths.data_raw / "access_metrics.csv"),
        "accessibility_tracts_parquet": sha256_file(tracts_pq),
        "accessibility_tracts_content_sha256": content_sha,
        "d04_summary_json": sha256_file(paths.results_audits / "d04_summary.json"),
    }
    prev_ver = {
        "d02_canonical_content_sha256": content_sha,
        "d02_content_hash_matches_expected": (
            content_sha == "78F738B8E380C4E9BECFBC3B7B12A75D7DCDF3E7D77192193E069627E88C59D7"
        ),
        "d04_output_manifest_mismatches": d04_mismatches,
    }

    tx_dir = paths.data_processed / "transactions"
    primary_scenarios: list[str] = list(pamps_cfg["scenario_collection"])
    min_support = float(configs["mining"]["mining"]["min_support"])
    pattern_length = int(configs["mining"]["mining"]["primary_pattern_length"])
    budget = int(configs["mining"]["selection"]["primary_budget"])

    hist_part = json.loads(
        (paths.data_manifests / "d02_historical_partition.json").read_text(encoding="utf-8")
    )
    cv_folds = json.loads(
        (paths.data_manifests / "d02_grouped_cv_folds.json").read_text(encoding="utf-8")
    )
    d04_fairness = pd.read_csv(paths.results_audits / "d04_candidate_pool_fairness.csv")
    d04_sel_df = pd.read_csv(paths.results_metrics / "d04_training_selection_results.csv")
    d04_pool_hashes = set(d04_sel_df["candidate_pool_hash"].unique().tolist())

    # 2. Synthetic verification
    syn_rows = _run_synthetic_fixtures()

    # 3. Primary 48-partition verification (96 PAMPS runs)
    partitions: list[tuple[str, list[str], set[str]]] = [
        ("historical_dev", hist_part["development_cities"], set(hist_part["evaluation_cities"])),
        *[(f["fold_id"], f["train_cities"], set(f["eval_cities"])) for f in cv_folds],
    ]

    selection_rows: list[dict[str, Any]] = []
    optimality_rows: list[dict[str, Any]] = []
    invariant_rows: list[dict[str, Any]] = []
    fairness_rows: list[dict[str, Any]] = []
    isolation_rows: list[dict[str, Any]] = []
    cross_method_rows: list[dict[str, Any]] = []
    agreement_rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []

    dev_datasets: dict[str, Any] = {}

    for part_id, tr_cities, ev_cities in partitions:
        datasets = {
            sid: load_transactions_from_parquet(
                tx_dir / f"{sid}.parquet",
                scenario_id=sid,
                city_ids=tr_cities,
                partition_id=part_id,
            )
            for sid in primary_scenarios
        }
        if part_id == "historical_dev":
            dev_datasets = datasets

        for sid, ds in datasets.items():
            isolation_rows.append(
                {
                    "partition_id": part_id,
                    "scenario_id": sid,
                    "train_records": ds.n_transactions,
                    "eval_cities_leaked": len(set(ds.city_ids) & ev_cities),
                    "isolated": len(set(ds.city_ids) & ev_cities) == 0,
                }
            )

        pool = construct_candidate_pool(
            list(datasets.values()),
            min_support=min_support,
            pattern_length=pattern_length,
            algorithm="apriori",
            partition_id=part_id,
            required_budget=budget,
        )
        mems = build_multi_scenario_memberships(datasets, pool.candidates)
        table = build_combination_coverage_table(pool, mems, primary_scenarios, budget)

        m01 = select_pamps_mean(pool, mems, primary_scenarios, budget, coverage_table=table)
        m02 = select_pamps_worst(pool, mems, primary_scenarios, budget, coverage_table=table)
        selection_rows.extend([m01.to_dict(), m02.to_dict()])

        # Independent oracle verification
        oracle = run_independent_pamps_oracle(datasets, pool, primary_scenarios, budget)
        optimality_rows.append(
            {
                "partition_id": part_id,
                "n_combinations": oracle["n_combinations"],
                "m01_exact_match": m01.selected_patterns == oracle["m01_oracle_selected"],
                "m01_obj_diff": abs(m01.objective_value - oracle["m01_oracle_obj"]),
                "m02_exact_match": m02.selected_patterns == oracle["m02_oracle_selected"],
                "m02_obj_diff": abs(m02.objective_value - oracle["m02_oracle_obj"]),
            }
        )

        # Mathematical invariants
        invariant_rows.append(verify_pamps_mathematical_invariants(m01, m02, table, mems))

        # Candidate pool fairness (compared against D04)
        p_hash = compute_candidate_pool_hash(pool)
        fairness_rows.append(
            {
                "partition_id": part_id,
                "candidate_count": len(pool.candidates),
                "pool_hash": p_hash,
                "matches_d04_pool": p_hash in d04_pool_hashes,
                "m01_budget_exact": m01.actual_selected_count == budget,
                "m02_budget_exact": m02.actual_selected_count == budget,
            }
        )

        # Cross-method training optimality checks against B01-B04
        nom_cfg = {"nominal_scenario": primary_scenarios[0]}
        b02 = select_patterns("B02_support_ranking", pool, mems, primary_scenarios, budget, nom_cfg)
        b03 = select_patterns(
            "B03_weighted_support_ranking", pool, mems, primary_scenarios, budget, nom_cfg
        )
        b04 = select_patterns(
            "B04_single_scenario_exact", pool, mems, primary_scenarios, budget, nom_cfg
        )
        b02_mean = mean_scenario_coverage(b02.scenario_training_coverage)
        b03_mean = mean_scenario_coverage(b03.scenario_training_coverage)
        b04_mean = mean_scenario_coverage(b04.scenario_training_coverage)
        b02_worst = worst_case_scenario_coverage(b02.scenario_training_coverage)
        b03_worst = worst_case_scenario_coverage(b03.scenario_training_coverage)
        b04_worst = worst_case_scenario_coverage(b04.scenario_training_coverage)

        max_other_mean = max(m02.mean_coverage, b02_mean, b03_mean, b04_mean)
        max_other_worst = max(m01.worst_case_coverage, b02_worst, b03_worst, b04_worst)
        cross_method_rows.append(
            {
                "partition_id": part_id,
                "m01_ge_all_means": m01.mean_coverage >= max_other_mean - 1e-12,
                "m02_ge_all_worsts": m02.worst_case_coverage >= max_other_worst - 1e-12,
            }
        )

        agreement_rows.append(
            {
                "partition_id": part_id,
                "m01_selected": " ; ".join(" + ".join(p) for p in m01.selected_patterns),
                "m02_selected": " ; ".join(" + ".join(p) for p in m02.selected_patterns),
                "identical_selection": m01.selected_patterns == m02.selected_patterns,
                "m01_mean": m01.mean_coverage,
                "m02_worst": m02.worst_case_coverage,
            }
        )

        if part_id == "historical_dev":
            diag_rows = build_combination_diagnostics(
                table, mems, m01, m02, nominal_scenario=primary_scenarios[0]
            )

    # 4. Representative sensitivity feasibility checks
    feas_configs = [
        ("single_scenario_walk_30m_p35_k2", ["walking_30m_p35"], 2, 2),
        ("two_scenarios_walk_drive_30m_p35_k2", ["walking_30m_p35", "driving_30m_p35"], 2, 2),
        (
            "three_scenarios_15m_p35_k2",
            ["walking_15m_p35", "cycling_15m_p35", "driving_15m_p35"],
            2,
            2,
        ),
        (
            "three_scenarios_30m_p20_k2",
            ["walking_30m_p20", "cycling_30m_p20", "driving_30m_p20"],
            2,
            2,
        ),
        (
            "three_scenarios_strict_lt_k2",
            [
                "walking_30m_p35__strict_lt",
                "cycling_30m_p35__strict_lt",
                "driving_30m_p35__strict_lt",
            ],
            2,
            2,
        ),
        (
            "three_scenarios_excl_zpop_k2",
            [
                "walking_30m_p35__exclude_zero_pop",
                "cycling_30m_p35__exclude_zero_pop",
                "driving_30m_p35__exclude_zero_pop",
            ],
            2,
            2,
        ),
        ("len3_budget3_feasible", primary_scenarios, 3, 3),
        ("len4_budget2_infeasible", primary_scenarios, 4, 2),
    ]
    feas_rows: list[dict[str, Any]] = []
    dev_cities = hist_part["development_cities"]
    for label, scens, p_len, req_b in feas_configs:
        s_ds = {
            sid: load_transactions_from_parquet(
                tx_dir / f"{sid}.parquet",
                scenario_id=sid,
                city_ids=dev_cities,
                partition_id="historical_dev",
            )
            for sid in scens
        }
        p_s = construct_candidate_pool(
            list(s_ds.values()),
            min_support=min_support,
            pattern_length=p_len,
            required_budget=req_b,
        )
        m_s = build_multi_scenario_memberships(s_ds, p_s.candidates)
        r1 = select_pamps_mean(p_s, m_s, scens, req_b)
        r2 = select_pamps_worst(p_s, m_s, scens, req_b)
        feas_rows.append(
            {
                "config_label": label,
                "n_scenarios": len(scens),
                "pattern_length": p_len,
                "candidate_count": len(p_s.candidates),
                "requested_budget": req_b,
                "m01_status": r1.feasibility_status,
                "m02_status": r2.feasibility_status,
            }
        )

    # 5. Preliminary performance measurement (5 repetitions on historical_dev)
    t_load0 = time.perf_counter()
    _ = {
        sid: load_transactions_from_parquet(
            tx_dir / f"{sid}.parquet",
            scenario_id=sid,
            city_ids=dev_cities,
            partition_id="historical_dev",
        )
        for sid in primary_scenarios
    }
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    dev_pool = construct_candidate_pool(
        list(dev_datasets.values()), min_support=min_support, pattern_length=pattern_length
    )
    t_m0 = time.perf_counter()
    dev_mems = build_multi_scenario_memberships(dev_datasets, dev_pool.candidates)
    mem_ms = (time.perf_counter() - t_m0) * 1000.0

    tracemalloc.start()
    dev_table = build_combination_coverage_table(dev_pool, dev_mems, primary_scenarios, budget)
    _, peak_cov_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    perf_rows: list[dict[str, Any]] = []
    pamps_fns = [("M01_pamps_mean", select_pamps_mean), ("M02_pamps_worst", select_pamps_worst)]
    for m_name, fn in pamps_fns:
        fn(dev_pool, dev_mems, primary_scenarios, budget, coverage_table=dev_table)
        times_ms: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            fn(dev_pool, dev_mems, primary_scenarios, budget, coverage_table=dev_table)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        perf_rows.append(
            {
                "partition_id": "historical_dev",
                "method_id": m_name,
                "tx_load_ms": round(load_ms, 4),
                "membership_build_ms": round(mem_ms, 4),
                "coverage_table_ms": dev_table.compute_time_ms,
                "evaluated_combinations": len(dev_table.combinations),
                "median_selection_ms": round(statistics.median(times_ms), 4),
                "min_selection_ms": round(min(times_ms), 4),
                "max_selection_ms": round(max(times_ms), 4),
                "peak_traced_kb": round(peak_cov_bytes / 1024.0, 2),
            }
        )

    # 6. Write outputs
    paths.results_audits.mkdir(parents=True, exist_ok=True)
    paths.results_metrics.mkdir(parents=True, exist_ok=True)
    paths.data_manifests.mkdir(parents=True, exist_ok=True)

    (paths.results_audits / "d05_previous_phase_verification.json").write_text(
        json.dumps(prev_ver, indent=2), encoding="utf-8"
    )
    pd.DataFrame(syn_rows).to_csv(
        paths.results_audits / "d05_synthetic_verification.csv", index=False
    )
    pd.DataFrame(optimality_rows).to_csv(
        paths.results_audits / "d05_optimality_verification.csv", index=False
    )
    pd.DataFrame(invariant_rows).to_csv(
        paths.results_audits / "d05_mathematical_invariants.csv", index=False
    )
    pd.DataFrame(fairness_rows).to_csv(
        paths.results_audits / "d05_candidate_pool_fairness.csv", index=False
    )
    pd.DataFrame(isolation_rows).to_csv(
        paths.results_audits / "d05_partition_isolation.csv", index=False
    )
    pd.DataFrame(feas_rows).to_csv(
        paths.results_audits / "d05_feasibility_checks.csv", index=False
    )
    pd.DataFrame(cross_method_rows).to_csv(
        paths.results_audits / "d05_cross_method_training_checks.csv", index=False
    )
    pd.DataFrame(selection_rows).to_csv(
        paths.results_metrics / "d05_training_selection_results.csv", index=False
    )
    pd.DataFrame(diag_rows).to_csv(
        paths.results_metrics / "d05_combination_diagnostics.csv", index=False
    )
    pd.DataFrame(agreement_rows).to_csv(
        paths.results_metrics / "d05_mean_worst_agreement.csv", index=False
    )
    pd.DataFrame(perf_rows).to_csv(
        paths.results_metrics / "d05_preliminary_performance.csv", index=False
    )

    post_hashes = {
        "access_zip": sha256_file(paths.data_raw / "access.zip"),
        "access_metrics_csv": sha256_file(paths.data_raw / "access_metrics.csv"),
        "accessibility_tracts_parquet": sha256_file(tracts_pq),
        "accessibility_tracts_content_sha256": compute_dataframe_content_hash(
            pd.read_parquet(tracts_pq, engine="pyarrow")
        ),
        "d04_summary_json": sha256_file(paths.results_audits / "d04_summary.json"),
    }
    if pre_hashes != post_hashes:
        raise RuntimeError("Frozen D00-D04 hashes changed during D05 verification!")

    (paths.data_manifests / "d05_input_manifest.json").write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "git_revision": _get_git_revision(paths.root),
                "input_hashes": pre_hashes,
                "hashes_verified_unchanged": True,
                "d04_fairness_partitions": int(len(d04_fairness)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    out_files = [
        paths.results_audits / "d05_previous_phase_verification.json",
        paths.results_audits / "d05_synthetic_verification.csv",
        paths.results_audits / "d05_optimality_verification.csv",
        paths.results_audits / "d05_mathematical_invariants.csv",
        paths.results_audits / "d05_candidate_pool_fairness.csv",
        paths.results_audits / "d05_partition_isolation.csv",
        paths.results_audits / "d05_feasibility_checks.csv",
        paths.results_audits / "d05_cross_method_training_checks.csv",
        paths.results_metrics / "d05_training_selection_results.csv",
        paths.results_metrics / "d05_combination_diagnostics.csv",
        paths.results_metrics / "d05_mean_worst_agreement.csv",
        paths.results_metrics / "d05_preliminary_performance.csv",
    ]
    (paths.data_manifests / "d05_output_manifest.json").write_text(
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

    ag_df = pd.DataFrame(agreement_rows)
    opt_df = pd.DataFrame(optimality_rows)
    inv_df = pd.DataFrame(invariant_rows)
    cm_df = pd.DataFrame(cross_method_rows)
    elapsed = time.perf_counter() - t_start

    oracle_ok = bool(opt_df["m01_exact_match"].all() and opt_df["m02_exact_match"].all())
    summary = {
        "execution_seconds": round(elapsed, 3),
        "partitions_verified": len(partitions),
        "total_pamps_runs": len(selection_rows),
        "all_oracle_exact_match": oracle_ok,
        "all_invariants_passed": bool(inv_df["all_invariants_passed"].all()),
        "all_cross_method_guarantees_hold": bool(
            cm_df["m01_ge_all_means"].all() and cm_df["m02_ge_all_worsts"].all()
        ),
        "all_partitions_isolated": bool(pd.DataFrame(isolation_rows)["isolated"].all()),
        "identical_m01_m02_partitions": int(ag_df["identical_selection"].sum()),
        "frozen_inputs_unchanged": True,
    }
    (paths.results_audits / "d05_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info("Completed D05 verification in %.2fs", elapsed)
    return summary


if __name__ == "__main__":
    run_d05_verification()
