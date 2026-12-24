"""Experiments E01 (mining correctness) and E02 (mining computational performance)."""

import statistics
import time
import tracemalloc
from typing import Any

import numpy as np

from urbanaccess.experimentation.configuration import ScenarioDatasetCache
from urbanaccess.mining import (
    build_transaction_dataset_from_lists,
    run_apriori,
    run_exhaustive,
    run_fp_growth,
    verify_all_miners_agree,
)


def run_e01_mining_correctness(
    cache: ScenarioDatasetCache,
    primary_scenarios: list[str],
    min_support: float = 0.05,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run E01 verification across real 49-city scenarios and synthetic vocabularies."""
    rows: list[dict[str, Any]] = []
    for sid in primary_scenarios:
        ds = cache.get_full(sid)
        res = verify_all_miners_agree(
            ds, min_support=min_support, max_length=4, include_mlxtend=True
        )
        res["dataset_type"] = "real_49_cities_descriptive"
        rows.append(res)

    rng = np.random.default_rng(seed)
    for n_items, n_tx, prob in [(4, 300, 0.35), (6, 500, 0.30), (8, 600, 0.25)]:
        vocab = tuple(f"Item_{i}" for i in range(n_items))
        mat = rng.random((n_tx, n_items)) < prob
        txs = [tuple(vocab[i] for i in range(n_items) if row[i]) for row in mat]
        ds_syn = build_transaction_dataset_from_lists(
            txs, vocabulary=vocab, scenario_id=f"syn_v{n_items}_n{n_tx}", partition_id="synthetic"
        )
        res_syn = verify_all_miners_agree(
            ds_syn, min_support=min_support, max_length=4, include_mlxtend=True
        )
        res_syn["dataset_type"] = "synthetic"
        rows.append(res_syn)
    return rows


def run_e02_mining_performance(
    cache: ScenarioDatasetCache,
    primary_scenarios: list[str],
    min_support: float = 0.05,
    seed: int = 42,
    reps: int = 5,
) -> list[dict[str, Any]]:
    """Run E02 computational performance benchmarks (warm-up + reps, tracemalloc labeled)."""
    datasets: list[tuple[str, str, Any]] = [
        ("real_49_cities", sid, cache.get_full(sid)) for sid in primary_scenarios
    ]
    rng = np.random.default_rng(seed)
    for n_items, n_tx in [(4, 10000), (8, 10000)]:
        vocab = tuple(f"S{i}" for i in range(n_items))
        mat = rng.random((n_tx, n_items)) < 0.30
        txs = [tuple(vocab[i] for i in range(n_items) if row[i]) for row in mat]
        datasets.append(
            (
                "synthetic_scalability",
                f"syn_v{n_items}_n{n_tx}",
                build_transaction_dataset_from_lists(
                    txs, vocabulary=vocab, scenario_id=f"syn_v{n_items}_n{n_tx}", partition_id="syn"
                ),
            )
        )

    rows: list[dict[str, Any]] = []
    algos = [("apriori", run_apriori), ("fp_growth", run_fp_growth), ("exhaustive", run_exhaustive)]

    for ds_type, label, ds in datasets:
        sparsity = 1.0 - (
            sum(len(t) for t in ds.transactions) / (ds.n_transactions * len(ds.vocabulary))
            if ds.n_transactions > 0
            else 0.0
        )
        for algo_name, fn in algos:
            fn(ds, min_support=min_support, max_length=4)  # warm-up
            timings_ms: list[float] = []
            peak_kb = 0.0
            n_found = 0
            for _ in range(reps):
                tracemalloc.start()
                t0 = time.perf_counter()
                res = fn(ds, min_support=min_support, max_length=4)
                timings_ms.append((time.perf_counter() - t0) * 1000.0)
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                peak_kb = max(peak_kb, peak / 1024.0)
                n_found = len(res.itemsets)

            rows.append(
                {
                    "dataset_type": ds_type,
                    "dataset_label": label,
                    "algorithm": algo_name,
                    "n_transactions": ds.n_transactions,
                    "vocab_size": len(ds.vocabulary),
                    "sparsity": round(sparsity, 4),
                    "min_support": min_support,
                    "max_length": 4,
                    "frequent_itemsets": n_found,
                    "repetitions": reps,
                    "median_runtime_ms": round(statistics.median(timings_ms), 4),
                    "iqr_runtime_ms": round(
                        float(np.percentile(timings_ms, 75) - np.percentile(timings_ms, 25)), 4
                    ),
                    "min_runtime_ms": round(min(timings_ms), 4),
                    "max_runtime_ms": round(max(timings_ms), 4),
                    "peak_traced_python_alloc_kb": round(peak_kb, 2),
                }
            )
    return rows
