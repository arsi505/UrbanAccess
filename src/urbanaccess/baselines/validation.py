"""Shared feasibility, budget, and coverage validation helpers for benchmarks."""

import math
from typing import Any

from urbanaccess.baselines.enumeration import compute_candidate_pool_hash
from urbanaccess.baselines.membership import ScenarioMembershipMatrix
from urbanaccess.baselines.types import BenchmarkResult
from urbanaccess.evaluation.primitives import unweighted_union_coverage, weighted_union_coverage
from urbanaccess.mining.candidate_pool import CandidatePool


def check_selection_feasibility(
    method_id: str,
    method_variant: str,
    candidate_pool: CandidatePool,
    memberships: dict[str, ScenarioMembershipMatrix],
    scenarios: list[str],
    nominal_scenario: str,
    budget: int,
    objective_name: str,
    require_positive_population: bool = False,
    random_seed: int | None = None,
) -> BenchmarkResult | None:
    """Validate budget, candidate count, and population; return infeasible result or None."""
    if budget < 0:
        raise ValueError(f"Selection budget must be nonnegative, got {budget}")

    pool_hash = compute_candidate_pool_hash(candidate_pool)
    scen_col_id = "|".join(scenarios)
    n_cands = len(candidate_pool.candidates)

    if budget == 0:
        return BenchmarkResult(
            method_id=method_id,
            method_variant=method_variant,
            partition_id=candidate_pool.partition_id,
            scenario_collection_id=scen_col_id,
            nominal_scenario=nominal_scenario,
            candidate_pool_hash=pool_hash,
            candidate_count=n_cands,
            requested_budget=0,
            actual_selected_count=0,
            selected_patterns=(),
            training_objective_name=objective_name,
            training_objective_value=0.0,
            scenario_training_coverage={s: 0.0 for s in scenarios},
            feasibility_status="feasible_empty_budget",
            random_seed=random_seed,
        )

    if n_cands < budget:
        return BenchmarkResult(
            method_id=method_id,
            method_variant=method_variant,
            partition_id=candidate_pool.partition_id,
            scenario_collection_id=scen_col_id,
            nominal_scenario=nominal_scenario,
            candidate_pool_hash=pool_hash,
            candidate_count=n_cands,
            requested_budget=budget,
            actual_selected_count=0,
            selected_patterns=(),
            training_objective_name=objective_name,
            training_objective_value=math.nan,
            scenario_training_coverage={s: math.nan for s in scenarios},
            feasibility_status="infeasible_insufficient_candidates",
            random_seed=random_seed,
            warnings=(f"candidate_count ({n_cands}) < requested_budget ({budget})",),
        )

    if require_positive_population:
        ref_mm = memberships[scenarios[0]]
        if ref_mm.n_records == 0 or ref_mm.total_population <= 0.0:
            return BenchmarkResult(
                method_id=method_id,
                method_variant=method_variant,
                partition_id=candidate_pool.partition_id,
                scenario_collection_id=scen_col_id,
                nominal_scenario=nominal_scenario,
                candidate_pool_hash=pool_hash,
                candidate_count=n_cands,
                requested_budget=budget,
                actual_selected_count=0,
                selected_patterns=(),
                training_objective_name=objective_name,
                training_objective_value=math.nan,
                scenario_training_coverage={s: math.nan for s in scenarios},
                feasibility_status="infeasible_zero_population",
                random_seed=random_seed,
                warnings=("total_eligible_population <= 0",),
            )

    return None


def compute_scenario_coverages(
    selected: tuple[tuple[str, ...], ...],
    memberships: dict[str, ScenarioMembershipMatrix],
    scenarios: list[str],
    weighted: bool = True,
) -> dict[str, float]:
    """Compute union coverage for a selected pattern tuple across scenarios."""
    out: dict[str, float] = {}
    for sid in scenarios:
        mm = memberships[sid]
        masks = mm.masks_for_selection(selected)
        if weighted:
            out[sid] = weighted_union_coverage(masks, mm.populations)
        else:
            out[sid] = unweighted_union_coverage(masks)
    return out


def validate_benchmark_result(
    result: BenchmarkResult,
    candidate_pool: CandidatePool,
) -> dict[str, Any]:
    """Verify that a feasible BenchmarkResult respects budget and candidate pool membership."""
    if result.feasibility_status == "feasible":
        assert result.actual_selected_count == result.requested_budget
        assert len(result.selected_patterns) == result.requested_budget
        assert len(set(result.selected_patterns)) == len(result.selected_patterns)
        pool_set = set(candidate_pool.candidates)
        assert all(p in pool_set for p in result.selected_patterns)
    return {
        "method_id": result.method_id,
        "method_variant": result.method_variant,
        "partition_id": result.partition_id,
        "feasible": result.feasibility_status.startswith("feasible"),
        "budget_exact": result.actual_selected_count == result.requested_budget
        if result.feasibility_status == "feasible"
        else True,
        "all_in_pool": set(result.selected_patterns).issubset(set(candidate_pool.candidates)),
    }
