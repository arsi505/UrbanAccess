"""Shared exact enumeration core for PAMPS M01 and M02 optimizers."""

import math
import time
from typing import Literal

from urbanaccess.baselines.enumeration import (
    canonical_selection_key,
    compute_candidate_pool_hash,
)
from urbanaccess.baselines.membership import ScenarioMembershipMatrix
from urbanaccess.mining.candidate_pool import CandidatePool
from urbanaccess.optimization.coverage_matrix import (
    CombinationCoverageTable,
    build_combination_coverage_table,
)
from urbanaccess.optimization.objectives import (
    compute_mean_objective,
    compute_worst_case_objective,
)
from urbanaccess.optimization.types import PAMPSResult

PAMPSMode = Literal["mean", "worst"]


def _make_infeasible_result(
    method_id: str,
    objective_name: str,
    candidate_pool: CandidatePool,
    scenarios: list[str],
    budget: int,
    status: str,
    warning: str,
) -> PAMPSResult:
    return PAMPSResult(
        method_id=method_id,
        method_variant="exact_enumeration",
        partition_id=candidate_pool.partition_id,
        scenario_collection_id="|".join(scenarios),
        candidate_pool_hash=compute_candidate_pool_hash(candidate_pool),
        candidate_count=len(candidate_pool.candidates),
        requested_budget=budget,
        actual_selected_count=0,
        selected_patterns=(),
        objective_name=objective_name,
        objective_value=math.nan,
        scenario_weighted_coverage={s: math.nan for s in scenarios},
        mean_coverage=math.nan,
        worst_case_coverage=math.nan,
        worst_case_scenarios=(),
        optimal_tie_count=None,
        evaluated_combinations=0,
        feasibility_status=status,
        runtime_ms=0.0,
        warnings=(warning,),
    )


def select_pamps_exact(
    mode: PAMPSMode,
    candidate_pool: CandidatePool,
    memberships: dict[str, ScenarioMembershipMatrix],
    scenarios: list[str],
    budget: int,
    coverage_table: CombinationCoverageTable | None = None,
    tol: float = 1e-12,
) -> PAMPSResult:
    """Solve M01 (mean) or M02 (worst-case) PAMPS optimization via exact enumeration."""
    t0 = time.perf_counter()
    if mode == "mean":
        method_id = "M01_pamps_mean"
        obj_name = "pamps_mean_population_coverage"
    elif mode == "worst":
        method_id = "M02_pamps_worst"
        obj_name = "pamps_worst_case_population_coverage"
    else:
        raise ValueError(f"Unsupported PAMPS mode: {mode}")

    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
        raise ValueError(f"Selection budget must be a nonnegative integer, got {budget}")
    if not scenarios:
        return _make_infeasible_result(
            method_id,
            obj_name,
            candidate_pool,
            [],
            budget,
            "infeasible_empty_scenarios",
            "Scenario collection is empty.",
        )

    missing_scens = [s for s in scenarios if s not in memberships]
    if missing_scens:
        raise ValueError(f"Missing memberships for scenarios: {missing_scens}")

    n_cands = len(candidate_pool.candidates)
    if budget > 0 and n_cands < budget:
        return _make_infeasible_result(
            method_id,
            obj_name,
            candidate_pool,
            scenarios,
            budget,
            "infeasible_insufficient_candidates",
            f"candidate_count ({n_cands}) < requested_budget ({budget})",
        )

    # Check positive population across all scenarios
    for sid in scenarios:
        mm = memberships[sid]
        if mm.n_records == 0 or mm.total_population <= 0.0:
            return _make_infeasible_result(
                method_id,
                obj_name,
                candidate_pool,
                scenarios,
                budget,
                "infeasible_zero_population",
                f"total_eligible_population <= 0 in scenario {sid}",
            )

    if budget == 0:
        zero_cov = {sid: 0.0 for sid in scenarios}
        return PAMPSResult(
            method_id=method_id,
            method_variant="exact_enumeration",
            partition_id=candidate_pool.partition_id,
            scenario_collection_id="|".join(scenarios),
            candidate_pool_hash=compute_candidate_pool_hash(candidate_pool),
            candidate_count=n_cands,
            requested_budget=0,
            actual_selected_count=0,
            selected_patterns=(),
            objective_name=obj_name,
            objective_value=0.0,
            scenario_weighted_coverage=zero_cov,
            mean_coverage=0.0,
            worst_case_coverage=0.0,
            worst_case_scenarios=tuple(sorted(scenarios)),
            optimal_tie_count=1,
            evaluated_combinations=1,
            feasibility_status="feasible_empty_budget",
            runtime_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )

    table = coverage_table or build_combination_coverage_table(
        candidate_pool, memberships, scenarios, budget
    )

    best_val = float("-inf")
    tied_best: list[tuple[tuple[str, ...], ...]] = []
    for combo in table.combinations:
        per_scen = table.coverage_by_combo[combo]
        if mode == "mean":
            val = compute_mean_objective(per_scen)
        else:
            val, _ = compute_worst_case_objective(per_scen, tol=tol)

        if math.isnan(val):
            return _make_infeasible_result(
                method_id,
                obj_name,
                candidate_pool,
                scenarios,
                budget,
                "infeasible_non_finite_objective",
                "Non-finite objective encountered.",
            )

        if val > best_val + tol:
            best_val = val
            tied_best = [combo]
        elif abs(val - best_val) <= tol:
            tied_best.append(combo)

    tied_best.sort(key=lambda sel: canonical_selection_key(sel, table.vocab_index))
    winner = tied_best[0]
    win_cov = table.coverage_by_combo[winner]
    mean_val = compute_mean_objective(win_cov)
    worst_val, worst_scens = compute_worst_case_objective(win_cov, tol=tol)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return PAMPSResult(
        method_id=method_id,
        method_variant="exact_enumeration",
        partition_id=candidate_pool.partition_id,
        scenario_collection_id="|".join(scenarios),
        candidate_pool_hash=compute_candidate_pool_hash(candidate_pool),
        candidate_count=n_cands,
        requested_budget=budget,
        actual_selected_count=len(winner),
        selected_patterns=winner,
        objective_name=obj_name,
        objective_value=best_val,
        scenario_weighted_coverage=win_cov,
        mean_coverage=mean_val,
        worst_case_coverage=worst_val,
        worst_case_scenarios=worst_scens,
        optimal_tie_count=len(tied_best),
        evaluated_combinations=len(table.combinations),
        feasibility_status="feasible",
        runtime_ms=round(elapsed_ms, 4),
    )
