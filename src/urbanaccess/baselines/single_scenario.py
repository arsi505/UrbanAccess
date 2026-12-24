"""B04: Single-scenario exact population coverage optimization."""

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
from urbanaccess.evaluation.primitives import weighted_union_coverage
from urbanaccess.mining.candidate_pool import CandidatePool


def select_single_scenario_exact(
    candidate_pool: CandidatePool,
    memberships: dict[str, ScenarioMembershipMatrix],
    scenarios: list[str],
    budget: int,
    nominal_scenario: str | None = None,
    tol: float = 1e-12,
) -> BenchmarkResult:
    """Select k patterns maximizing weighted union coverage in one nominal scenario."""
    t0 = time.perf_counter()
    nom = nominal_scenario or scenarios[0]
    obj_name = f"single_scenario_weighted_coverage_{nom}"

    infeasible = check_selection_feasibility(
        method_id="B04_single_scenario_exact",
        method_variant="exact_enumeration",
        candidate_pool=candidate_pool,
        memberships=memberships,
        scenarios=scenarios,
        nominal_scenario=nom,
        budget=budget,
        objective_name=obj_name,
        require_positive_population=True,
    )
    if infeasible is not None:
        return infeasible

    mm_nom = memberships[nom]
    v_idx = {it: i for i, it in enumerate(mm_nom.vocabulary)}

    def objective(sel: tuple[tuple[str, ...], ...]) -> float:
        return weighted_union_coverage(mm_nom.masks_for_selection(sel), mm_nom.populations)

    best_sel, best_val, n_eval, tie_count = exact_enumerate_k_subsets(
        candidate_pool.candidates, budget, objective, v_idx, tol=tol
    )
    scen_covs = compute_scenario_coverages(best_sel, memberships, scenarios, weighted=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return BenchmarkResult(
        method_id="B04_single_scenario_exact",
        method_variant="exact_enumeration",
        partition_id=candidate_pool.partition_id,
        scenario_collection_id="|".join(scenarios),
        nominal_scenario=nom,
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
