"""B03: Population-weighted individual pattern support ranking."""

import time

import numpy as np

from urbanaccess.baselines.enumeration import (
    canonical_pattern_key,
    canonical_selection_sort,
    compute_candidate_pool_hash,
)
from urbanaccess.baselines.membership import ScenarioMembershipMatrix
from urbanaccess.baselines.types import BenchmarkResult
from urbanaccess.baselines.validation import (
    check_selection_feasibility,
    compute_scenario_coverages,
)
from urbanaccess.evaluation.primitives import weighted_itemset_support
from urbanaccess.mining.candidate_pool import CandidatePool


def select_by_weighted_support_ranking(
    candidate_pool: CandidatePool,
    memberships: dict[str, ScenarioMembershipMatrix],
    scenarios: list[str],
    budget: int,
    nominal_scenario: str | None = None,
    variant: str = "nominal",
) -> BenchmarkResult:
    """Rank candidates independently by population-weighted support and select top k."""
    t0 = time.perf_counter()
    nom = nominal_scenario or scenarios[0]
    if variant not in {"nominal", "mean_weighted_support"}:
        raise ValueError(f"Unsupported B03 variant: {variant}")

    obj_name = (
        f"nominal_weighted_support_{nom}"
        if variant == "nominal"
        else "mean_scenario_weighted_support"
    )
    infeasible = check_selection_feasibility(
        method_id="B03_weighted_support_ranking",
        method_variant=variant,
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

    vocab = memberships[scenarios[0]].vocabulary
    v_idx = {it: i for i, it in enumerate(vocab)}

    scores: dict[tuple[str, ...], float] = {}
    for cand in candidate_pool.candidates:
        if variant == "nominal":
            mm = memberships[nom]
            scores[cand] = weighted_itemset_support(mm.masks[mm.index_of(cand)], mm.populations)
        else:
            vals = [
                weighted_itemset_support(
                    memberships[s].masks[memberships[s].index_of(cand)],
                    memberships[s].populations,
                )
                for s in scenarios
            ]
            scores[cand] = float(np.mean(vals, dtype=np.float64))

    ranked = sorted(
        candidate_pool.candidates,
        key=lambda p: (-scores[p], canonical_pattern_key(p, v_idx)),
    )
    selected = canonical_selection_sort(tuple(ranked[:budget]), v_idx)
    obj_val = float(np.mean([scores[p] for p in selected]))
    scen_covs = compute_scenario_coverages(selected, memberships, scenarios, weighted=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return BenchmarkResult(
        method_id="B03_weighted_support_ranking",
        method_variant=variant,
        partition_id=candidate_pool.partition_id,
        scenario_collection_id="|".join(scenarios),
        nominal_scenario=nom,
        candidate_pool_hash=compute_candidate_pool_hash(candidate_pool),
        candidate_count=len(candidate_pool.candidates),
        requested_budget=budget,
        actual_selected_count=len(selected),
        selected_patterns=selected,
        training_objective_name=obj_name,
        training_objective_value=obj_val,
        scenario_training_coverage=scen_covs,
        feasibility_status="feasible",
        evaluated_combinations=len(candidate_pool.candidates),
        runtime_ms=round(elapsed_ms, 4),
    )
