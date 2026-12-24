"""Validation helpers for held-out evaluation and leakage prevention."""

from urbanaccess.mining.candidate_pool import CandidatePool
from urbanaccess.mining.transactions import TransactionDataset


def validate_heldout_evaluation_inputs(
    selected_patterns: tuple[tuple[str, ...], ...],
    candidate_pool: CandidatePool,
    budget: int,
    train_datasets: dict[str, TransactionDataset],
    eval_datasets: dict[str, TransactionDataset],
) -> None:
    """Validate candidate membership, exact budget, and zero train/eval GEOID overlap."""
    if len(selected_patterns) != budget:
        raise ValueError(
            f"Selected pattern count ({len(selected_patterns)}) != budget ({budget})."
        )
    if len(set(selected_patterns)) != len(selected_patterns):
        raise ValueError("Duplicate patterns in selected_patterns.")
    pool_set = set(candidate_pool.candidates)
    if not all(p in pool_set for p in selected_patterns):
        raise ValueError("Selected patterns must belong to the training candidate pool.")

    for sid, tr_ds in train_datasets.items():
        if sid not in eval_datasets:
            continue
        ev_ds = eval_datasets[sid]
        shared_cities = set(tr_ds.city_ids) & set(ev_ds.city_ids)
        if shared_cities:
            raise AssertionError(f"City leakage in {sid}: {shared_cities}")
        shared_geoids = set(tr_ds.geoids) & set(ev_ds.geoids)
        if shared_geoids:
            raise AssertionError(f"GEOID leakage in {sid}: {len(shared_geoids)} shared")
