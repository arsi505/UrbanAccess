"""Genuine level-wise Apriori frequent itemset miner."""

import itertools
from collections import Counter

from urbanaccess.mining.support import sort_itemsets_canonical, validate_mining_inputs
from urbanaccess.mining.transactions import TransactionDataset
from urbanaccess.mining.types import FrequentItemset, MiningResult


def _generate_apriori_candidates(
    prev_frequent: list[tuple[str, ...]],
    k: int,
    vocab_index: dict[str, int],
) -> list[tuple[str, ...]]:
    """Join frequent (k-1)-itemsets sharing (k-2) prefix and apply Apriori pruning."""
    prev_set = set(prev_frequent)
    candidates: set[tuple[str, ...]] = set()

    for i in range(len(prev_frequent)):
        a = prev_frequent[i]
        for j in range(i + 1, len(prev_frequent)):
            b = prev_frequent[j]
            if a[:-1] != b[:-1]:
                break
            merged = tuple(sorted((*a, b[-1]), key=vocab_index.__getitem__))
            # Apriori pruning: every (k-1)-subset must be frequent
            if all(sub in prev_set for sub in itertools.combinations(merged, k - 1)):
                candidates.add(merged)

    return sorted(candidates, key=lambda c: tuple(vocab_index[it] for it in c))


def run_apriori(
    dataset: TransactionDataset,
    min_support: float = 0.05,
    max_length: int | None = None,
) -> MiningResult:
    """Discover frequent itemsets via level-wise Apriori with candidate pruning."""
    min_support_count = validate_mining_inputs(dataset, min_support, max_length)
    n_tx = dataset.n_transactions
    if n_tx == 0:
        return MiningResult(
            algorithm="apriori",
            itemsets=[],
            total_transactions=0,
            min_support=float(min_support),
            min_support_count=0,
            max_length=max_length,
            scenario_id=dataset.scenario_id,
            partition_id=dataset.partition_id,
            iteration_stats={},
        )

    vocab_index = dataset.vocab_index
    n_vocab = len(dataset.vocabulary)
    max_k = n_vocab if max_length is None else min(max_length, n_vocab)

    # Stage 1: Count individual items (k=1)
    item_counts: Counter[str] = Counter()
    tx_sets = [frozenset(tx) for tx in dataset.transactions]
    for tx in dataset.transactions:
        item_counts.update(tx)

    frequent_counts: dict[tuple[str, ...], int] = {}
    prev_frequent: list[tuple[str, ...]] = []
    for item in dataset.vocabulary:
        cnt = item_counts.get(item, 0)
        if cnt >= min_support_count:
            pat = (item,)
            prev_frequent.append(pat)
            frequent_counts[pat] = cnt

    iteration_stats: dict[int, dict[str, int]] = {
        1: {"candidates": len(dataset.vocabulary), "frequent": len(prev_frequent)}
    }

    # Stage 2..k: Join, prune, and count candidate support
    for k in range(2, max_k + 1):
        if len(prev_frequent) < 2:
            break
        candidates = _generate_apriori_candidates(prev_frequent, k, vocab_index)
        if not candidates:
            break

        cand_sets = [(cand, frozenset(cand)) for cand in candidates]
        counts = [0] * len(cand_sets)
        for tx_s in tx_sets:
            if len(tx_s) < k:
                continue
            for idx, (_, c_set) in enumerate(cand_sets):
                if c_set.issubset(tx_s):
                    counts[idx] += 1

        next_frequent: list[tuple[str, ...]] = []
        for (cand, _), cnt in zip(cand_sets, counts):
            if cnt >= min_support_count:
                next_frequent.append(cand)
                frequent_counts[cand] = cnt

        iteration_stats[k] = {"candidates": len(candidates), "frequent": len(next_frequent)}
        if not next_frequent:
            break
        prev_frequent = next_frequent

    ordered = sort_itemsets_canonical(frequent_counts, dataset.vocabulary)
    itemsets = [
        FrequentItemset(
            algorithm="apriori",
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
        algorithm="apriori",
        itemsets=itemsets,
        total_transactions=n_tx,
        min_support=float(min_support),
        min_support_count=min_support_count,
        max_length=max_length,
        scenario_id=dataset.scenario_id,
        partition_id=dataset.partition_id,
        iteration_stats=iteration_stats,
    )
