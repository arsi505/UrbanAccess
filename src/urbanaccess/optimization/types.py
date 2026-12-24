"""Data structures for PAMPS optimization results and combination diagnostics."""

from dataclasses import dataclass, field

from urbanaccess.baselines.types import BenchmarkResult


@dataclass(frozen=True)
class PAMPSResult:
    """Standardized immutable output structure for M01 (PAMPS Mean) and M02 (PAMPS Worst)."""

    method_id: str
    method_variant: str
    partition_id: str
    scenario_collection_id: str
    candidate_pool_hash: str
    candidate_count: int
    requested_budget: int
    actual_selected_count: int
    selected_patterns: tuple[tuple[str, ...], ...]
    objective_name: str
    objective_value: float
    scenario_weighted_coverage: dict[str, float]
    mean_coverage: float
    worst_case_coverage: float
    worst_case_scenarios: tuple[str, ...]
    optimal_tie_count: int | None
    evaluated_combinations: int
    feasibility_status: str
    runtime_ms: float = 0.0
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        """Serialize PAMPS result to a flat dictionary for tabular reporting."""
        return {
            "method_id": self.method_id,
            "method_variant": self.method_variant,
            "partition_id": self.partition_id,
            "scenario_collection_id": self.scenario_collection_id,
            "candidate_pool_hash": self.candidate_pool_hash,
            "candidate_count": self.candidate_count,
            "requested_budget": self.requested_budget,
            "actual_selected_count": self.actual_selected_count,
            "selected_patterns": " ; ".join(" + ".join(p) for p in self.selected_patterns),
            "objective_name": self.objective_name,
            "objective_value": self.objective_value,
            "mean_coverage": self.mean_coverage,
            "worst_case_coverage": self.worst_case_coverage,
            "worst_case_scenarios": "|".join(self.worst_case_scenarios),
            "optimal_tie_count": self.optimal_tie_count,
            "evaluated_combinations": self.evaluated_combinations,
            "feasibility_status": self.feasibility_status,
            "runtime_ms": self.runtime_ms,
            "warnings": " ; ".join(self.warnings),
            **{f"cov_{sid}": val for sid, val in sorted(self.scenario_weighted_coverage.items())},
        }

    def to_benchmark_result(self) -> BenchmarkResult:
        """Convert PAMPSResult into a BenchmarkResult for unified registry callers."""
        return BenchmarkResult(
            method_id=self.method_id,
            method_variant=self.method_variant,
            partition_id=self.partition_id,
            scenario_collection_id=self.scenario_collection_id,
            nominal_scenario="multi_scenario",
            candidate_pool_hash=self.candidate_pool_hash,
            candidate_count=self.candidate_count,
            requested_budget=self.requested_budget,
            actual_selected_count=self.actual_selected_count,
            selected_patterns=self.selected_patterns,
            training_objective_name=self.objective_name,
            training_objective_value=self.objective_value,
            scenario_training_coverage=self.scenario_weighted_coverage,
            feasibility_status=self.feasibility_status,
            random_seed=None,
            evaluated_combinations=self.evaluated_combinations,
            optimal_tie_count=self.optimal_tie_count,
            runtime_ms=self.runtime_ms,
            warnings=self.warnings,
        )
