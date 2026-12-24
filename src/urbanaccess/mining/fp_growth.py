"""Genuine FP-Growth frequent itemset miner using an explicit FP-tree."""

from collections import Counter

from urbanaccess.mining.support import sort_itemsets_canonical, validate_mining_inputs
from urbanaccess.mining.transactions import TransactionDataset
from urbanaccess.mining.types import FrequentItemset, MiningResult


class FPNode:
    """Node in a Frequent Pattern (FP) prefix tree."""

    __slots__ = ("item", "count", "parent", "children", "node_link")

    def __init__(self, item: str | None, count: int, parent: "FPNode | None") -> None:
        self.item: str | None = item
        self.count: int = count
        self.parent: FPNode | None = parent
        self.children: dict[str, FPNode] = {}
        self.node_link: FPNode | None = None


class FPTree:
    """FP-tree with header table and node-link chains."""

    def __init__(self) -> None:
        self.root: FPNode = FPNode(item=None, count=0, parent=None)
        self.header_counts: dict[str, int] = {}
        self.header_heads: dict[str, FPNode | None] = {}
        self.header_tails: dict[str, FPNode | None] = {}

    def insert_path(self, ordered_items: list[str], count: int) -> None:
        """Insert a frequency-ordered transaction path into the FP-tree."""
        current = self.root
        for item in ordered_items:
            if item in current.children:
                child = current.children[item]
                child.count += count
            else:
                child = FPNode(item=item, count=count, parent=current)
                current.children[item] = child
                # Append to header node-link chain in O(1)
                if item not in self.header_heads or self.header_heads[item] is None:
                    self.header_heads[item] = child
                    self.header_tails[item] = child
                else:
                    tail = self.header_tails[item]
                    assert tail is not None
                    tail.node_link = child
                    self.header_tails[item] = child
            current = child

    def extract_conditional_pattern_base(self, item: str) -> list[tuple[list[str], int]]:
        """Traverse node-links for `item` and ascend parent pointers to build prefix paths."""
        base: list[tuple[list[str], int]] = []
        node = self.header_heads.get(item)
        while node is not None:
            path: list[str] = []
            parent = node.parent
            while parent is not None and parent.item is not None:
                path.append(parent.item)
                parent = parent.parent
            if path:
                path.reverse()
                base.append((path, node.count))
            node = node.node_link
        return base


def _build_fp_tree(
    weighted_paths: list[tuple[tuple[str, ...] | list[str], int]],
    min_support_count: int,
    vocab_index: dict[str, int],
) -> tuple[FPTree | None, list[str]]:
    """Count frequent items, order deterministically, and build an FP-tree."""
    counts: Counter[str] = Counter()
    for items, weight in weighted_paths:
        for item in items:
            counts[item] += weight

    frequent_items = [item for item, cnt in counts.items() if cnt >= min_support_count]
    if not frequent_items:
        return None, []

    # Deterministic descending support order, canonical index tie-breaker
    ordered_vocab = sorted(
        frequent_items,
        key=lambda it: (-counts[it], vocab_index[it]),
    )
    rank = {item: idx for idx, item in enumerate(ordered_vocab)}

    tree = FPTree()
    for item in ordered_vocab:
        tree.header_counts[item] = counts[item]
        tree.header_heads[item] = None
        tree.header_tails[item] = None

    for items, weight in weighted_paths:
        filtered = sorted((it for it in items if it in rank), key=rank.__getitem__)
        if filtered:
            tree.insert_path(filtered, weight)

    return tree, ordered_vocab


def _mine_fp_tree(
    tree: FPTree,
    ordered_vocab: list[str],
    suffix: tuple[str, ...],
    min_support_count: int,
    max_length: int | None,
    vocab_index: dict[str, int],
    discovered: dict[tuple[str, ...], int],
) -> None:
    """Recursively mine frequent itemsets from an FP-tree via conditional trees."""
    for item in reversed(ordered_vocab):
        new_pattern = tuple(sorted((*suffix, item), key=vocab_index.__getitem__))
        discovered[new_pattern] = tree.header_counts[item]

        if max_length is not None and len(new_pattern) >= max_length:
            continue

        cond_base = tree.extract_conditional_pattern_base(item)
        if cond_base:
            cond_tree, cond_vocab = _build_fp_tree(cond_base, min_support_count, vocab_index)
            if cond_tree is not None and cond_vocab:
                _mine_fp_tree(
                    cond_tree,
                    cond_vocab,
                    new_pattern,
                    min_support_count,
                    max_length,
                    vocab_index,
                    discovered,
                )


def run_fp_growth(
    dataset: TransactionDataset,
    min_support: float = 0.05,
    max_length: int | None = None,
) -> MiningResult:
    """Discover frequent itemsets via genuine FP-tree construction and recursive mining."""
    min_support_count = validate_mining_inputs(dataset, min_support, max_length)
    n_tx = dataset.n_transactions
    if n_tx == 0:
        return MiningResult(
            algorithm="fp_growth",
            itemsets=[],
            total_transactions=0,
            min_support=float(min_support),
            min_support_count=0,
            max_length=max_length,
            scenario_id=dataset.scenario_id,
            partition_id=dataset.partition_id,
        )

    vocab_index = dataset.vocab_index
    # Group identical transactions by multiplicity for compact initial insertion
    tx_multiplicity: Counter[tuple[str, ...]] = Counter(dataset.transactions)
    weighted_paths = [(tx, cnt) for tx, cnt in tx_multiplicity.items() if tx]

    tree, ordered_vocab = _build_fp_tree(weighted_paths, min_support_count, vocab_index)
    discovered: dict[tuple[str, ...], int] = {}
    if tree is not None and ordered_vocab:
        _mine_fp_tree(
            tree,
            ordered_vocab,
            (),
            min_support_count,
            max_length,
            vocab_index,
            discovered,
        )

    ordered = sort_itemsets_canonical(discovered, dataset.vocabulary)
    itemsets = [
        FrequentItemset(
            algorithm="fp_growth",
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
        algorithm="fp_growth",
        itemsets=itemsets,
        total_transactions=n_tx,
        min_support=float(min_support),
        min_support_count=min_support_count,
        max_length=max_length,
        scenario_id=dataset.scenario_id,
        partition_id=dataset.partition_id,
    )
