"""Mathematical support definitions and boundary validation."""

import math
from typing import Iterable

from urbanaccess.mining.transactions import TransactionDataset


def compute_min_support_count(total_transactions: int, min_support: float) -> int:
    """Compute exact integer minimum support count avoiding floating-point boundary errors."""
    if not isinstance(min_support, (int, float)) or not (0.0 < float(min_support) <= 1.0):
        raise ValueError(f"min_support must be in (0.0, 1.0], got {min_support}")
    if total_transactions <= 0:
        return 0
    return max(1, int(math.ceil(float(min_support) * total_transactions - 1e-12)))


def validate_mining_inputs(
    dataset: TransactionDataset,
    min_support: float,
    max_length: int | None,
) -> int:
    """Validate dataset, min_support, and max_length, returning min_support_count."""
    if not isinstance(min_support, (int, float)) or not (0.0 < float(min_support) <= 1.0):
        raise ValueError(f"min_support must be in (0.0, 1.0], got {min_support}")
    if max_length is not None and (not isinstance(max_length, int) or max_length < 1):
        raise ValueError(f"max_length must be a positive integer or None, got {max_length}")
    return compute_min_support_count(dataset.n_transactions, float(min_support))


def count_itemset_support(
    transactions: Iterable[tuple[str, ...]],
    itemset: tuple[str, ...],
) -> int:
    """Count transactions containing all items in a nonempty itemset."""
    if not itemset:
        raise ValueError("Empty itemset is not valid for frequent pattern support counting.")
    target = set(itemset)
    return sum(1 for tx in transactions if target.issubset(tx))


def sort_itemsets_canonical(
    itemset_counts: dict[tuple[str, ...], int],
    vocabulary: tuple[str, ...],
) -> list[tuple[tuple[str, ...], int]]:
    """Sort itemsets deterministically by (length, canonical item index tuple)."""
    order = {item: idx for idx, item in enumerate(vocabulary)}
    return sorted(
        itemset_counts.items(),
        key=lambda kv: (len(kv[0]), tuple(order[item] for item in kv[0])),
    )
