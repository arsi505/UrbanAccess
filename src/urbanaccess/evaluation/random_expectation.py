"""Exact random baseline expectation on held-out evaluation records."""

import itertools
from typing import Any

import numpy as np

from urbanaccess.evaluation.heldout import evaluate_frozen_selection
from urbanaccess.mining.candidate_pool import CandidatePool
from urbanaccess.mining.transactions import TransactionDataset


def evaluate_exact_random_expectation(
    candidate_pool: CandidatePool,
    eval_datasets: dict[str, TransactionDataset],
    scenarios: list[str],
    budget: int,
    exclude_geoids: set[str] | None = None,
) -> dict[str, Any]:
    """Evaluate every C(|P|, k) combination independently before macro-averaging."""
    combos = list(itertools.combinations(candidate_pool.candidates, budget))
    macro_worsts: list[float] = []
    macro_means: list[float] = []
    pooled_worsts: list[float] = []
    pooled_means: list[float] = []

    for combo in combos:
        res = evaluate_frozen_selection(
            combo,
            method_id="B01_random_enum",
            method_variant="exact_expectation",
            eval_datasets=eval_datasets,
            scenarios=scenarios,
            exclude_geoids=exclude_geoids,
        )
        aggs = res["aggregations"]
        macro_worsts.append(aggs["D_macro_city_worst_coverage"])
        macro_means.append(aggs["B_macro_city_mean_coverage"])
        pooled_worsts.append(aggs["C_pooled_worst_coverage"])
        pooled_means.append(aggs["A_pooled_mean_coverage"])

    return {
        "n_combinations": len(combos),
        "macro_worst_mean": float(np.mean(macro_worsts)),
        "macro_worst_std": float(np.std(macro_worsts, ddof=0)),
        "macro_mean_mean": float(np.mean(macro_means)),
        "macro_mean_std": float(np.std(macro_means, ddof=0)),
        "pooled_worst_mean": float(np.mean(pooled_worsts)),
        "pooled_mean_mean": float(np.mean(pooled_means)),
    }
