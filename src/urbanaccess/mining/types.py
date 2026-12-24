"""Shared data structures for UrbanAccess frequent pattern mining."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FrequentItemset:
    """Canonical representation of a discovered frequent itemset."""

    algorithm: str
    itemset: tuple[str, ...]
    length: int
    support_count: int
    relative_support: float
    total_transactions: int
    min_support: float
    min_support_count: int
    scenario_id: str
    partition_id: str

    def to_dict(self) -> dict[str, object]:
        """Serialize itemset record to a flat dictionary."""
        return {
            "algorithm": self.algorithm,
            "itemset": " | ".join(self.itemset),
            "length": self.length,
            "support_count": self.support_count,
            "relative_support": self.relative_support,
            "total_transactions": self.total_transactions,
            "min_support": self.min_support,
            "min_support_count": self.min_support_count,
            "scenario_id": self.scenario_id,
            "partition_id": self.partition_id,
        }


@dataclass
class MiningResult:
    """Complete output of a frequent itemset mining run."""

    algorithm: str
    itemsets: list[FrequentItemset]
    total_transactions: int
    min_support: float
    min_support_count: int
    max_length: int | None
    scenario_id: str
    partition_id: str
    iteration_stats: dict[int, dict[str, int]] = field(default_factory=dict)

    def as_count_map(self) -> dict[tuple[str, ...], int]:
        """Return mapping from canonical itemset tuple to integer support count."""
        return {item.itemset: item.support_count for item in self.itemsets}


@dataclass(frozen=True)
class AssociationRule:
    """Canonical representation of a directional association rule A -> B."""

    antecedent: tuple[str, ...]
    consequent: tuple[str, ...]
    support_count: int
    support: float
    antecedent_support: float
    consequent_support: float
    confidence: float
    lift: float
    scenario_id: str
    partition_id: str

    def to_dict(self) -> dict[str, object]:
        """Serialize rule record to a flat dictionary."""
        return {
            "antecedent": " | ".join(self.antecedent),
            "consequent": " | ".join(self.consequent),
            "support_count": self.support_count,
            "support": self.support,
            "antecedent_support": self.antecedent_support,
            "consequent_support": self.consequent_support,
            "confidence": self.confidence,
            "lift": self.lift,
            "scenario_id": self.scenario_id,
            "partition_id": self.partition_id,
        }
