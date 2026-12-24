"""B01: Uniform random pattern selection and exact random expectation."""

import itertools
import time
from typing import Any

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
from urbanaccess.evaluation.primitives import mean_scenario_coverage, weighted_union_coverage
from urbanaccess.mining.candidate_pool import CandidatePool


def select_random(
    candidate_pool: CandidatePool,
    memberships: dict[str, ScenarioMembershipMatrix],
    scenarios: list[str],
    budget: int,
    seed: int = 42,
    nominal_scenario: str | None = None,
) -> BenchmarkResult:
    """Sample k distinct patterns uniformly without replacement using a fixed seed."""
    t0 = time.perf_counter()
    nom = nominal_scenario or scenarios[0]
    infeasible = check_selection_feasibility(
        method_id="B01_random",
        method_variant="uniform_without_replacement",
        candidate_pool=candidate_pool,
        memberships=memberships,
        scenarios=scenarios,
        nominal_scenario=nom,
        budget=budget,
        objective_name="uniform_random_mean_weighted_coverage",
        require_positive_population=False,
        random_seed=seed,
    )
    if infeasible is not None:
        return infeasible

    vocab_index = memberships[scenarios[0]].vocabulary
    v_idx = {it: i for i, it in enumerate(vocab_index)}
    ordered_cands = sorted(candidate_pool.candidates, key=lambda p: canonical_pattern_key(p, v_idx))

    rng = np.random.default_rng(seed)
    chosen_indices = rng.choice(len(ordered_cands), size=budget, replace=False)
    selected = canonical_selection_sort(tuple(ordered_cands[int(i)] for i in chosen_indices), v_idx)

    scen_covs = compute_scenario_coverages(selected, memberships, scenarios, weighted=True)
    obj_val = mean_scenario_coverage(scen_covs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return BenchmarkResult(
        method_id="B01_random",
        method_variant="uniform_without_replacement",
        partition_id=candidate_pool.partition_id,
        scenario_collection_id="|".join(scenarios),
        nominal_scenario=nom,
        candidate_pool_hash=compute_candidate_pool_hash(candidate_pool),
        candidate_count=len(ordered_cands),
        requested_budget=budget,
        actual_selected_count=len(selected),
        selected_patterns=selected,
        training_objective_name="uniform_random_mean_weighted_coverage",
        training_objective_value=obj_val,
        scenario_training_coverage=scen_covs,
        feasibility_status="feasible",
        random_seed=seed,
        evaluated_combinations=1,
        optimal_tie_count=None,
        runtime_ms=round(elapsed_ms, 4),
    )


def exact_random_expectation(
    candidate_pool: CandidatePool,
    memberships: dict[str, ScenarioMembershipMatrix],
    scenarios: list[str],
    budget: int,
) -> dict[str, Any]:
    """Compute exact uniform mean and std across all C(|P|, k) selections."""
    combos = list(itertools.combinations(candidate_pool.candidates, budget))
    mean_covs: list[float] = []
    worst_covs: list[float] = []

    for combo in combos:
        per_scen = {
            sid: weighted_union_coverage(
                memberships[sid].masks_for_selection(combo),
                memberships[sid].populations,
            )
            for sid in scenarios
        }
        mean_covs.append(float(np.mean(list(per_scen.values()))))
        worst_covs.append(float(min(per_scen.values())))

    return {
        "n_combinations": len(combos),
        "exact_mean_coverage": float(np.mean(mean_covs)),
        "exact_std_mean_coverage": float(np.std(mean_covs, ddof=0)),
        "exact_mean_worst_coverage": float(np.mean(worst_covs)),
        "exact_std_worst_coverage": float(np.std(worst_covs, ddof=0)),
    }
