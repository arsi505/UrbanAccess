"""Independent exhaustive itemset enumeration reference oracle."""

import itertools

from urbanaccess.mining.support import sort_itemsets_canonical, validate_mining_inputs
from urbanaccess.mining.transactions import TransactionDataset
from urbanaccess.mining.types import FrequentItemset, MiningResult


def run_exhaustive(
    dataset: TransactionDataset,
    min_support: float = 0.05,
    max_length: int | None = None,
) -> MiningResult:
    """Enumerate all nonempty subsets up to max_length and count occurrences directly."""
    min_support_count = validate_mining_inputs(dataset, min_support, max_length)
    n_tx = dataset.n_transactions
    if n_tx == 0:
        return MiningResult(
            algorithm="exhaustive",
            itemsets=[],
            total_transactions=0,
            min_support=float(min_support),
            min_support_count=0,
            max_length=max_length,
            scenario_id=dataset.scenario_id,
            partition_id=dataset.partition_id,
        )

    max_k = (
        len(dataset.vocabulary)
        if max_length is None
        else min(max_length, len(dataset.vocabulary))
    )
    tx_sets = [frozenset(tx) for tx in dataset.transactions]
    discovered: dict[tuple[str, ...], int] = {}

    for k in range(1, max_k + 1):
        for subset in itertools.combinations(dataset.vocabulary, k):
            sub_set = frozenset(subset)
            cnt = sum(1 for tx_s in tx_sets if sub_set.issubset(tx_s))
            if cnt >= min_support_count:
                discovered[subset] = cnt

    ordered = sort_itemsets_canonical(discovered, dataset.vocabulary)
    itemsets = [
        FrequentItemset(
            algorithm="exhaustive",
            itemset=pat,
            length=len(pat),
            support_count=cnt,
            relative_support=cnt / n_tx,
            total_transactions=n_tx,
            min_support=float(min_support),
            min_support_count=min_support_count,
            scenario_id=dataset.scenario_id,
            partition_id=dataset.partition_id,
        )
        for pat, cnt in ordered
    ]

    return MiningResult(
        algorithm="exhaustive",
        itemsets=itemsets,
        total_transactions=n_tx,
        min_support=float(min_support),
        min_support_count=min_support_count,
        max_length=max_length,
        scenario_id=dataset.scenario_id,
        partition_id=dataset.partition_id,
    )
