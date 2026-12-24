"""Training-partition-aware candidate pattern pool construction."""

from dataclasses import dataclass
from typing import Callable

from urbanaccess.mining.apriori import run_apriori
from urbanaccess.mining.exhaustive import run_exhaustive
from urbanaccess.mining.fp_growth import run_fp_growth
from urbanaccess.mining.support import count_itemset_support
from urbanaccess.mining.transactions import TransactionDataset
from urbanaccess.mining.types import MiningResult


@dataclass(frozen=True)
class CandidatePool:
    """Reusable candidate itemset pool across a collection of training scenarios."""

    partition_id: str
    pattern_length: int
    min_support: float
    scenario_ids: tuple[str, ...]
    candidates: tuple[tuple[str, ...], ...]
    frequent_in_scenarios: dict[tuple[str, ...], tuple[str, ...]]
    support_counts: dict[str, dict[tuple[str, ...], int]]
    relative_supports: dict[str, dict[tuple[str, ...], float]]
    total_transactions_by_scenario: dict[str, int]
    is_empty: bool
    meets_budget: bool | None


_MINER_DISPATCH: dict[str, Callable[[TransactionDataset, float, int | None], MiningResult]] = {
    "apriori": run_apriori,
    "fp_growth": run_fp_growth,
    "exhaustive": run_exhaustive,
}


def construct_candidate_pool(
    scenario_datasets: list[TransactionDataset],
    min_support: float = 0.05,
    pattern_length: int = 2,
    algorithm: str = "apriori",
    partition_id: str = "train",
    required_budget: int | None = None,
) -> CandidatePool:
    """Construct union-of-frequent-itemsets candidate pool across training scenarios."""
    if algorithm not in _MINER_DISPATCH:
        raise ValueError(f"Unknown mining algorithm: {algorithm}")
    if not scenario_datasets:
        raise ValueError("scenario_datasets must not be empty.")

    miner = _MINER_DISPATCH[algorithm]
    vocab_index = scenario_datasets[0].vocab_index

    frequent_map: dict[tuple[str, ...], list[str]] = {}
    mining_counts_by_scen: dict[str, dict[tuple[str, ...], int]] = {}
    tx_counts_by_scen: dict[str, int] = {}

    for ds in scenario_datasets:
        res = miner(ds, min_support, pattern_length)
        tx_counts_by_scen[ds.scenario_id] = ds.n_transactions
        mining_counts_by_scen[ds.scenario_id] = res.as_count_map()
        for item in res.itemsets:
            if item.length == pattern_length:
                frequent_map.setdefault(item.itemset, []).append(ds.scenario_id)

    sorted_candidates = tuple(
        sorted(frequent_map.keys(), key=lambda pat: tuple(vocab_index[it] for it in pat))
    )

    support_counts: dict[str, dict[tuple[str, ...], int]] = {}
    relative_supports: dict[str, dict[tuple[str, ...], float]] = {}

    for ds in scenario_datasets:
        sid = ds.scenario_id
        n_tx = ds.n_transactions
        s_counts: dict[tuple[str, ...], int] = {}
        r_supps: dict[tuple[str, ...], float] = {}
        known_counts = mining_counts_by_scen[sid]

        for cand in sorted_candidates:
            # Compute support even when candidate is infrequent in this scenario
            cnt = (
                known_counts[cand]
                if cand in known_counts
                else count_itemset_support(ds.transactions, cand)
            )
            s_counts[cand] = cnt
            r_supps[cand] = (cnt / n_tx) if n_tx > 0 else 0.0

        support_counts[sid] = s_counts
        relative_supports[sid] = r_supps

    meets_budget = (
        None if required_budget is None else (len(sorted_candidates) >= required_budget)
    )

    return CandidatePool(
        partition_id=partition_id,
        pattern_length=pattern_length,
        min_support=float(min_support),
        scenario_ids=tuple(ds.scenario_id for ds in scenario_datasets),
        candidates=sorted_candidates,
        frequent_in_scenarios={c: tuple(frequent_map[c]) for c in sorted_candidates},
        support_counts=support_counts,
        relative_supports=relative_supports,
        total_transactions_by_scenario=tx_counts_by_scen,
        is_empty=(len(sorted_candidates) == 0),
        meets_budget=meets_budget,
    )
