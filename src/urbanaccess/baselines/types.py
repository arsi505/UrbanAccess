"""Shared benchmark result data structures for UrbanAccess."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BenchmarkResult:
    """Standardized immutable output structure for all benchmark pattern selectors."""

    method_id: str
    method_variant: str
    partition_id: str
    scenario_collection_id: str
    nominal_scenario: str
    candidate_pool_hash: str
    candidate_count: int
    requested_budget: int
    actual_selected_count: int
    selected_patterns: tuple[tuple[str, ...], ...]
    training_objective_name: str
    training_objective_value: float
    scenario_training_coverage: dict[str, float]
    feasibility_status: str
    random_seed: int | None = None
    evaluated_combinations: int = 0
    optimal_tie_count: int | None = None
    runtime_ms: float = 0.0
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        """Serialize benchmark result to a flat dictionary for tabular reporting."""
        return {
            "method_id": self.method_id,
            "method_variant": self.method_variant,
            "partition_id": self.partition_id,
            "scenario_collection_id": self.scenario_collection_id,
            "nominal_scenario": self.nominal_scenario,
            "candidate_pool_hash": self.candidate_pool_hash,
            "candidate_count": self.candidate_count,
            "requested_budget": self.requested_budget,
            "actual_selected_count": self.actual_selected_count,
            "selected_patterns": " ; ".join(" + ".join(p) for p in self.selected_patterns),
            "training_objective_name": self.training_objective_name,
            "training_objective_value": self.training_objective_value,
            "feasibility_status": self.feasibility_status,
            "random_seed": self.random_seed,
            "evaluated_combinations": self.evaluated_combinations,
            "optimal_tie_count": self.optimal_tie_count,
            "runtime_ms": self.runtime_ms,
            "warnings": " ; ".join(self.warnings),
            **{f"cov_{sid}": val for sid, val in sorted(self.scenario_training_coverage.items())},
        }
