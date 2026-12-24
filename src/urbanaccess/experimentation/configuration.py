"""Partition-isolated transaction caching and method dispatch for D07."""

from dataclasses import replace
from pathlib import Path
from typing import Any

from urbanaccess.baselines import build_multi_scenario_memberships, select_patterns
from urbanaccess.baselines.types import BenchmarkResult
from urbanaccess.mining import (
    CandidatePool,
    TransactionDataset,
    construct_candidate_pool,
    load_transactions_from_parquet,
)


class ScenarioDatasetCache:
    """Load each frozen D02 Parquet file once and slice deterministically by city_ids."""

    def __init__(self, tx_dir: Path) -> None:
        self.tx_dir = tx_dir
        self._full_cache: dict[str, TransactionDataset] = {}

    def get_full(self, scenario_id: str) -> TransactionDataset:
        """Return full-dataset TransactionDataset for descriptive diagnostics only."""
        if scenario_id not in self._full_cache:
            self._full_cache[scenario_id] = load_transactions_from_parquet(
                self.tx_dir / f"{scenario_id}.parquet",
                scenario_id=scenario_id,
                partition_id="full_descriptive",
            )
        return self._full_cache[scenario_id]

    def get_subset(
        self,
        scenario_id: str,
        city_ids: list[str],
        partition_id: str,
    ) -> TransactionDataset:
        """Slice a TransactionDataset cleanly to `city_ids` without cross-partition leakage."""
        full = self.get_full(scenario_id)
        allowed = set(city_ids)
        idx = [i for i, c in enumerate(full.city_ids) if c in allowed]
        return replace(
            full,
            transactions=tuple(full.transactions[i] for i in idx),
            record_ids=tuple(full.record_ids[i] for i in idx),
            city_ids=tuple(full.city_ids[i] for i in idx),
            geoids=tuple(full.geoids[i] for i in idx),
            populations=tuple(full.populations[i] for i in idx),
            partition_id=partition_id,
        )


def dispatch_method_selection(
    method_id: str,
    pool: CandidatePool,
    memberships: dict[str, Any],
    scenarios: list[str],
    budget: int,
    seed: int = 42,
) -> BenchmarkResult:
    """Dispatch any of the 7 primary methods or 3 matched ablation variants."""
    nom = scenarios[0]
    if method_id == "B01_random":
        return select_patterns(
            "B01_random",
            pool,
            memberships,
            scenarios,
            budget,
            {"seed": seed, "nominal_scenario": nom},
        )
    if method_id == "B02_support_ranking":
        return select_patterns(
            "B02_support_ranking",
            pool,
            memberships,
            scenarios,
            budget,
            {"nominal_scenario": nom, "variant": "nominal"},
        )
    if method_id == "B02_support_ranking__mean_support":
        return select_patterns(
            "B02_support_ranking",
            pool,
            memberships,
            scenarios,
            budget,
            {"nominal_scenario": nom, "variant": "mean_support"},
        )
    if method_id == "B03_weighted_support_ranking":
        return select_patterns(
            "B03_weighted_support_ranking",
            pool,
            memberships,
            scenarios,
            budget,
            {"nominal_scenario": nom, "variant": "nominal"},
        )
    if method_id == "B03_weighted_support_ranking__mean_weighted_support":
        return select_patterns(
            "B03_weighted_support_ranking",
            pool,
            memberships,
            scenarios,
            budget,
            {"nominal_scenario": nom, "variant": "mean_weighted_support"},
        )
    if method_id == "B04_single_scenario_exact":
        return select_patterns(
            "B04_single_scenario_exact",
            pool,
            memberships,
            scenarios,
            budget,
            {"nominal_scenario": nom},
        )
    if method_id == "B05_unweighted_multiscenario_exact":
        return select_patterns(
            "B05_unweighted_multiscenario_exact",
            pool,
            memberships,
            scenarios,
            budget,
            {"variant": "mean"},
        )
    if method_id == "B05_unweighted_multiscenario_exact__worst_case":
        return select_patterns(
            "B05_unweighted_multiscenario_exact",
            pool,
            memberships,
            scenarios,
            budget,
            {"variant": "worst_case"},
        )
    if method_id in {"M01_pamps_mean", "M02_pamps_worst"}:
        return select_patterns(method_id, pool, memberships, scenarios, budget)
    raise ValueError(f"Unknown D07 method_id: {method_id}")


def build_training_pool_and_memberships(
    cache: ScenarioDatasetCache,
    scenarios: list[str],
    train_cities: list[str],
    partition_id: str,
    min_support: float,
    pattern_length: int,
    budget: int,
) -> tuple[dict[str, TransactionDataset], CandidatePool, dict[str, Any]]:
    """Construct training-only candidate pool and membership matrices."""
    tr_ds = {s: cache.get_subset(s, train_cities, f"{partition_id}_train") for s in scenarios}
    pool = construct_candidate_pool(
        list(tr_ds.values()),
        min_support=min_support,
        pattern_length=pattern_length,
        algorithm="apriori",
        partition_id=partition_id,
        required_budget=budget,
    )
    mems = build_multi_scenario_memberships(tr_ds, pool.candidates)
    return tr_ds, pool, mems
