"""B05: Unweighted multi-scenario exact collective coverage optimization."""

import time

from urbanaccess.baselines.enumeration import (
    compute_candidate_pool_hash,
    exact_enumerate_k_subsets,
)
from urbanaccess.baselines.membership import ScenarioMembershipMatrix
from urbanaccess.baselines.types import BenchmarkResult
from urbanaccess.baselines.validation import (
    check_selection_feasibility,
    compute_scenario_coverages,
)
from urbanaccess.evaluation.primitives import (
    mean_scenario_coverage,
    unweighted_union_coverage,
    worst_case_scenario_coverage,
)
from urbanaccess.mining.candidate_pool import CandidatePool


def select_unweighted_multiscenario_exact(
    candidate_pool: CandidatePool,
    memberships: dict[str, ScenarioMembershipMatrix],
    scenarios: list[str],
    budget: int,
    variant: str = "mean",
    tol: float = 1e-12,
) -> BenchmarkResult:
    """Select k patterns maximizing mean (or worst-case) unweighted coverage across scenarios."""
    t0 = time.perf_counter()
    if variant not in {"mean", "worst_case"}:
        raise ValueError(f"Unsupported B05 variant: {variant}")

    obj_name = (
        "unweighted_mean_scenario_coverage"
        if variant == "mean"
        else "unweighted_worst_case_scenario_coverage"
    )
    infeasible = check_selection_feasibility(
        method_id="B05_unweighted_multiscenario_exact",
        method_variant=variant,
        candidate_pool=candidate_pool,
        memberships=memberships,
        scenarios=scenarios,
        nominal_scenario="multi_scenario",
        budget=budget,
        objective_name=obj_name,
        require_positive_population=False,
    )
    if infeasible is not None:
        return infeasible

    v_idx = {it: i for i, it in enumerate(memberships[scenarios[0]].vocabulary)}

    def objective(sel: tuple[tuple[str, ...], ...]) -> float:
        per_scen = {
            sid: unweighted_union_coverage(memberships[sid].masks_for_selection(sel))
            for sid in scenarios
        }
        if variant == "mean":
            return mean_scenario_coverage(per_scen)
        return worst_case_scenario_coverage(per_scen)

    best_sel, best_val, n_eval, tie_count = exact_enumerate_k_subsets(
        candidate_pool.candidates, budget, objective, v_idx, tol=tol
    )
    scen_covs = compute_scenario_coverages(best_sel, memberships, scenarios, weighted=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return BenchmarkResult(
        method_id="B05_unweighted_multiscenario_exact",
        method_variant=variant,
        partition_id=candidate_pool.partition_id,
        scenario_collection_id="|".join(scenarios),
        nominal_scenario="multi_scenario",
        candidate_pool_hash=compute_candidate_pool_hash(candidate_pool),
        candidate_count=len(candidate_pool.candidates),
        requested_budget=budget,
        actual_selected_count=len(best_sel),
        selected_patterns=best_sel,
        training_objective_name=obj_name,
        training_objective_value=best_val,
        scenario_training_coverage=scen_covs,
        feasibility_status="feasible",
        evaluated_combinations=n_eval,
        optimal_tie_count=tie_count,
        runtime_ms=round(elapsed_ms, 4),
    )
