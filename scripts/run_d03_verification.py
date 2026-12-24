"""Run the complete UrbanAccess Phase D03 frequent pattern mining verification."""

import json
import logging
import statistics
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlxtend
import numpy as np
import pandas as pd

from urbanaccess.config import load_all_configs
from urbanaccess.ingestion import sha256_file
from urbanaccess.mining import (
    build_transaction_dataset_from_lists,
    construct_candidate_pool,
    count_itemset_support,
    generate_association_rules,
    load_transactions_from_parquet,
    run_apriori,
    run_exhaustive,
    run_fp_growth,
    verify_all_miners_agree,
)
from urbanaccess.paths import get_project_paths
from urbanaccess.preprocessing import compute_dataframe_content_hash


def _setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("urbanaccess.d03")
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


def _run_synthetic_checks(seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # Manual fixture
    manual_ds = build_transaction_dataset_from_lists(
        [
            ["Grocery", "Healthcare"],
            ["Grocery", "Healthcare", "Education"],
            ["Grocery"],
            [],
            ["Education", "Social support"],
            ["Grocery", "Healthcare"],
        ],
        scenario_id="manual_fixture",
        partition_id="synthetic",
    )
    rows.append(verify_all_miners_agree(manual_ds, min_support=0.30, max_length=4))

    # Randomized synthetic datasets (including vocabularies > 4 items)
    rng = np.random.default_rng(seed)
    configs = [
        ("rand_v4_n200", 4, 200, 0.35, 0.05, 4),
        ("rand_v6_n500", 6, 500, 0.30, 0.05, 4),
        ("rand_v8_n600", 8, 600, 0.25, 0.05, 3),
        ("rand_v8_dense", 8, 300, 0.50, 0.15, 4),
    ]
    for name, n_items, n_tx, prob, min_sup, max_len in configs:
        vocab = tuple(f"Item_{i}" for i in range(n_items))
        mat = rng.random((n_tx, n_items)) < prob
        txs = [tuple(vocab[i] for i in range(n_items) if row[i]) for row in mat]
        ds = build_transaction_dataset_from_lists(
            txs, vocabulary=vocab, scenario_id=name, partition_id="synthetic"
        )
        rows.append(verify_all_miners_agree(ds, min_support=min_sup, max_length=max_len))
    return rows


def _benchmark_algorithms(
    dataset: Any,
    label: str,
    min_support: float,
    max_length: int,
    reps: int = 5,
) -> list[dict[str, Any]]:
    algos = [
        ("apriori", run_apriori),
        ("fp_growth", run_fp_growth),
        ("exhaustive", run_exhaustive),
    ]
    out: list[dict[str, Any]] = []
    for algo_name, fn in algos:
        # Warm-up run
        fn(dataset, min_support=min_support, max_length=max_length)
        timings_ms: list[float] = []
        peak_kb = 0.0
        n_found = 0
        for _ in range(reps):
            tracemalloc.start()
            t0 = time.perf_counter()
            res = fn(dataset, min_support=min_support, max_length=max_length)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            timings_ms.append(elapsed_ms)
            peak_kb = max(peak_kb, peak / 1024.0)
            n_found = len(res.itemsets)

        out.append(
            {
                "benchmark_label": label,
                "algorithm": algo_name,
                "n_transactions": dataset.n_transactions,
                "vocab_size": len(dataset.vocabulary),
                "min_support": min_support,
                "max_length": max_length,
                "frequent_itemsets": n_found,
                "repetitions": reps,
                "median_runtime_ms": round(statistics.median(timings_ms), 4),
                "min_runtime_ms": round(min(timings_ms), 4),
                "max_runtime_ms": round(max(timings_ms), 4),
                "peak_traced_memory_kb": round(peak_kb, 2),
            }
        )
    return out


def run_d03_verification() -> dict[str, Any]:
    """Execute complete Phase D03 frequent pattern mining verification."""
    start_time = time.perf_counter()
    paths = get_project_paths()
    configs = load_all_configs(paths.configs)
    mining_cfg = configs["mining"]
    seed = int(configs["experiment"]["experiment"]["random_seed"])
    min_support = float(mining_cfg["mining"]["min_support"])
    primary_len = int(mining_cfg["mining"]["primary_pattern_length"])
    budget = int(mining_cfg["selection"]["primary_budget"])

    logger = _setup_logger(paths.results_logs / "d03_execution.log")
    logger.info("Starting UrbanAccess Phase D03 Frequent Pattern Mining Verification")

    # 1. Verify frozen input artifacts
    tracts_pq = paths.data_processed / "accessibility_tracts.parquet"
    tracts_df = pd.read_parquet(tracts_pq, engine="pyarrow")
    content_sha = compute_dataframe_content_hash(tracts_df)

    input_hashes = {
        "access_zip": sha256_file(paths.data_raw / "access.zip"),
        "access_metrics_csv": sha256_file(paths.data_raw / "access_metrics.csv"),
        "accessibility_tracts_parquet": sha256_file(tracts_pq),
        "accessibility_tracts_content_sha256": content_sha,
        "d02_scenario_catalog_csv": sha256_file(paths.data_manifests / "d02_scenario_catalog.csv"),
        "d02_historical_partition_json": sha256_file(
            paths.data_manifests / "d02_historical_partition.json"
        ),
        "d02_grouped_cv_folds_json": sha256_file(
            paths.data_manifests / "d02_grouped_cv_folds.json"
        ),
    }
    logger.info("Verified accessibility_tracts content SHA-256: %s", content_sha)

    scenario_catalog = pd.read_csv(paths.data_manifests / "d02_scenario_catalog.csv")
    hist_part = json.loads(
        (paths.data_manifests / "d02_historical_partition.json").read_text(encoding="utf-8")
    )
    cv_folds = json.loads(
        (paths.data_manifests / "d02_grouped_cv_folds.json").read_text(encoding="utf-8")
    )

    tx_dir = paths.data_processed / "transactions"
    primary_scenarios = ["walking_30m_p35", "cycling_30m_p35", "driving_30m_p35"]

    # 2. Synthetic verification
    synthetic_rows = _run_synthetic_checks(seed)
    logger.info("Completed %d synthetic verification checks", len(synthetic_rows))

    # 3. Real-data verification: Historical dev partition + 47 grouped-CV training folds
    agreement_rows: list[dict[str, Any]] = []
    support_rows: list[dict[str, Any]] = []
    rule_rows: list[dict[str, Any]] = []
    pool_rows: list[dict[str, Any]] = []
    isolation_rows: list[dict[str, Any]] = []

    dev_cities = hist_part["development_cities"]
    eval_cities_hist = set(hist_part["evaluation_cities"])
    dev_datasets: list[Any] = []

    for sid in primary_scenarios:
        ds = load_transactions_from_parquet(
            tx_dir / f"{sid}.parquet",
            scenario_id=sid,
            city_ids=dev_cities,
            partition_id="historical_dev",
        )
        dev_datasets.append(ds)
        isolation_rows.append(
            {
                "partition_id": "historical_dev",
                "scenario_id": sid,
                "train_rows": ds.n_transactions,
                "eval_cities_present": len(set(ds.city_ids) & eval_cities_hist),
                "isolated": len(set(ds.city_ids) & eval_cities_hist) == 0,
            }
        )
        agreement_rows.append(verify_all_miners_agree(ds, min_support=min_support, max_length=4))

        res = run_apriori(ds, min_support=min_support, max_length=4)
        for item in res.itemsets:
            # Independently verify count
            ind_cnt = count_itemset_support(ds.transactions, item.itemset)
            assert ind_cnt == item.support_count
            support_rows.append(item.to_dict())

        rules = generate_association_rules(res, ds.vocabulary)
        for rule in rules:
            rule_rows.append(rule.to_dict())

    dev_pool = construct_candidate_pool(
        dev_datasets,
        min_support=min_support,
        pattern_length=primary_len,
        algorithm="apriori",
        partition_id="historical_dev",
        required_budget=budget,
    )
    pool_rows.append(
        {
            "partition_id": "historical_dev",
            "pattern_length": primary_len,
            "min_support": min_support,
            "candidate_count": len(dev_pool.candidates),
            "candidates": " ; ".join(" + ".join(c) for c in dev_pool.candidates),
            "is_empty": dev_pool.is_empty,
            "meets_budget": dev_pool.meets_budget,
        }
    )

    # 47 Grouped CV training folds across 3 primary scenarios
    for fold in cv_folds:
        fid = fold["fold_id"]
        tr_cities = fold["train_cities"]
        ev_cities = set(fold["eval_cities"])
        fold_datasets: list[Any] = []
        for sid in primary_scenarios:
            ds = load_transactions_from_parquet(
                tx_dir / f"{sid}.parquet",
                scenario_id=sid,
                city_ids=tr_cities,
                partition_id=fid,
            )
            fold_datasets.append(ds)
            isolation_rows.append(
                {
                    "partition_id": fid,
                    "scenario_id": sid,
                    "train_rows": ds.n_transactions,
                    "eval_cities_present": len(set(ds.city_ids) & ev_cities),
                    "isolated": len(set(ds.city_ids) & ev_cities) == 0,
                }
            )
            agreement_rows.append(
                verify_all_miners_agree(ds, min_support=min_support, max_length=4)
            )

        f_pool = construct_candidate_pool(
            fold_datasets,
            min_support=min_support,
            pattern_length=primary_len,
            algorithm="apriori",
            partition_id=fid,
            required_budget=budget,
        )
        pool_rows.append(
            {
                "partition_id": fid,
                "pattern_length": primary_len,
                "min_support": min_support,
                "candidate_count": len(f_pool.candidates),
                "candidates": " ; ".join(" + ".join(c) for c in f_pool.candidates),
                "is_empty": f_pool.is_empty,
                "meets_budget": f_pool.meets_budget,
            }
        )

    # 4. Verify all 81 materialized scenario files with custom miners (full-dataset diagnostic)
    for sid in scenario_catalog["scenario_id"].tolist():
        ds_full = load_transactions_from_parquet(
            tx_dir / f"{sid}.parquet",
            scenario_id=sid,
            partition_id="full_diagnostic",
        )
        agreement_rows.append(
            verify_all_miners_agree(
                ds_full, min_support=min_support, max_length=4, include_mlxtend=False
            )
        )

    logger.info("Completed %d real-data algorithm agreement checks", len(agreement_rows))

    # 5. Preliminary performance checks
    perf_rows: list[dict[str, Any]] = []
    for ds in dev_datasets:
        perf_rows.extend(
            _benchmark_algorithms(
                ds, f"historical_dev_{ds.scenario_id}", min_support=min_support, max_length=4
            )
        )
    # Synthetic 8-item engineering benchmark
    rng = np.random.default_rng(seed)
    vocab8 = tuple(f"S{i}" for i in range(8))
    mat8 = rng.random((5000, 8)) < 0.30
    ds8 = build_transaction_dataset_from_lists(
        [tuple(vocab8[i] for i in range(8) if row[i]) for row in mat8],
        vocabulary=vocab8,
        scenario_id="synthetic_v8_n5000",
        partition_id="synthetic_benchmark",
    )
    perf_rows.extend(
        _benchmark_algorithms(ds8, "synthetic_v8_n5000", min_support=0.05, max_length=4)
    )

    # 6. Write outputs
    paths.results_audits.mkdir(parents=True, exist_ok=True)
    paths.results_metrics.mkdir(parents=True, exist_ok=True)
    paths.data_manifests.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(agreement_rows).to_csv(
        paths.results_audits / "d03_algorithm_agreement.csv", index=False
    )
    pd.DataFrame(synthetic_rows).to_csv(
        paths.results_audits / "d03_synthetic_verification.csv", index=False
    )
    pd.DataFrame(support_rows).to_csv(
        paths.results_audits / "d03_support_verification.csv", index=False
    )
    pd.DataFrame(rule_rows).to_csv(
        paths.results_audits / "d03_rule_verification.csv", index=False
    )
    pd.DataFrame(pool_rows).to_csv(
        paths.results_audits / "d03_candidate_pool_audit.csv", index=False
    )
    pd.DataFrame(isolation_rows).to_csv(
        paths.results_audits / "d03_partition_isolation.csv", index=False
    )
    pd.DataFrame(perf_rows).to_csv(
        paths.results_metrics / "d03_preliminary_performance.csv", index=False
    )

    # Verify frozen input hashes remain unchanged
    post_hashes = {
        "access_zip": sha256_file(paths.data_raw / "access.zip"),
        "access_metrics_csv": sha256_file(paths.data_raw / "access_metrics.csv"),
        "accessibility_tracts_parquet": sha256_file(tracts_pq),
        "accessibility_tracts_content_sha256": compute_dataframe_content_hash(
            pd.read_parquet(tracts_pq, engine="pyarrow")
        ),
        "d02_scenario_catalog_csv": sha256_file(paths.data_manifests / "d02_scenario_catalog.csv"),
        "d02_historical_partition_json": sha256_file(
            paths.data_manifests / "d02_historical_partition.json"
        ),
        "d02_grouped_cv_folds_json": sha256_file(
            paths.data_manifests / "d02_grouped_cv_folds.json"
        ),
    }
    if input_hashes != post_hashes:
        raise RuntimeError("Frozen input hashes changed during D03 verification!")

    (paths.data_manifests / "d03_input_manifest.json").write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "mlxtend_version": mlxtend.__version__,
                "input_hashes": input_hashes,
                "hashes_verified_unchanged": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    output_files = [
        paths.results_audits / "d03_algorithm_agreement.csv",
        paths.results_audits / "d03_synthetic_verification.csv",
        paths.results_audits / "d03_support_verification.csv",
        paths.results_audits / "d03_rule_verification.csv",
        paths.results_audits / "d03_candidate_pool_audit.csv",
        paths.results_audits / "d03_partition_isolation.csv",
        paths.results_metrics / "d03_preliminary_performance.csv",
    ]
    (paths.data_manifests / "d03_output_manifest.json").write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "outputs": {
                    str(p.relative_to(paths.root)): {
                        "size_bytes": p.stat().st_size,
                        "sha256": sha256_file(p),
                    }
                    for p in output_files
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - start_time
    ag_df = pd.DataFrame(agreement_rows)
    syn_df = pd.DataFrame(synthetic_rows)
    iso_df = pd.DataFrame(isolation_rows)

    summary = {
        "execution_seconds": round(elapsed, 3),
        "mlxtend_version": mlxtend.__version__,
        "synthetic_checks_count": len(syn_df),
        "synthetic_all_agree": bool(
            syn_df["custom_agree"].all()
            and syn_df["mlxtend_apriori_agree"].all()
            and syn_df["mlxtend_fpgrowth_agree"].all()
        ),
        "real_checks_count": len(ag_df),
        "real_custom_all_agree": bool(ag_df["custom_agree"].all()),
        "real_mlxtend_all_agree": bool(
            ag_df["mlxtend_apriori_agree"].all() and ag_df["mlxtend_fpgrowth_agree"].all()
        ),
        "scenarios_covered_diagnostic": int(len(scenario_catalog)),
        "partitions_isolated": bool(iso_df["isolated"].all()),
        "historical_dev_candidates": len(dev_pool.candidates),
        "rules_verified_count": len(rule_rows),
        "frozen_inputs_unchanged": True,
    }
    (paths.results_audits / "d03_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info("Completed D03 verification in %.2fs", elapsed)
    return summary


if __name__ == "__main__":
    run_d03_verification()
