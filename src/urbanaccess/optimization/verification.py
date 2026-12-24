"""Independent optimality oracle and mathematical invariant verification for PAMPS."""

import itertools
from typing import Any

from urbanaccess.baselines.enumeration import (
    canonical_selection_key,
    canonical_selection_sort,
)
from urbanaccess.baselines.membership import ScenarioMembershipMatrix
from urbanaccess.mining.candidate_pool import CandidatePool
from urbanaccess.mining.transactions import TransactionDataset
from urbanaccess.optimization.coverage_matrix import CombinationCoverageTable
from urbanaccess.optimization.types import PAMPSResult


def run_independent_pamps_oracle(
    datasets: dict[str, TransactionDataset],
    candidate_pool: CandidatePool,
    scenarios: list[str],
    budget: int,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Deliberately simple pure-Python reference evaluator independent of NumPy masks."""
    combos = list(itertools.combinations(candidate_pool.candidates, budget))
    vocab_idx = datasets[scenarios[0]].vocab_index

    best_mean = float("-inf")
    best_worst = float("-inf")
    mean_ties: list[tuple[tuple[str, ...], ...]] = []
    worst_ties: list[tuple[tuple[str, ...], ...]] = []

    for raw_combo in combos:
        combo = canonical_selection_sort(raw_combo, vocab_idx)
        combo_sets = [set(p) for p in combo]
        scen_covs: dict[str, float] = {}

        for sid in scenarios:
            ds = datasets[sid]
            total_pop = sum(ds.populations)
            covered_pop = 0.0
            for tx, w in zip(ds.transactions, ds.populations):
                tx_set = set(tx)
                if any(p_set.issubset(tx_set) for p_set in combo_sets):
                    covered_pop += w
            scen_covs[sid] = covered_pop / total_pop

        mean_v = sum(scen_covs.values()) / len(scenarios)
        worst_v = min(scen_covs.values())

        if mean_v > best_mean + tol:
            best_mean = mean_v
            mean_ties = [combo]
        elif abs(mean_v - best_mean) <= tol:
            mean_ties.append(combo)

        if worst_v > best_worst + tol:
            best_worst = worst_v
            worst_ties = [combo]
        elif abs(worst_v - best_worst) <= tol:
            worst_ties.append(combo)

    mean_ties.sort(key=lambda s: canonical_selection_key(s, vocab_idx))
    worst_ties.sort(key=lambda s: canonical_selection_key(s, vocab_idx))

    return {
        "n_combinations": len(combos),
        "m01_oracle_selected": mean_ties[0],
        "m01_oracle_obj": best_mean,
        "m01_oracle_ties": len(mean_ties),
        "m02_oracle_selected": worst_ties[0],
        "m02_oracle_obj": best_worst,
        "m02_oracle_ties": len(worst_ties),
    }


def verify_pamps_mathematical_invariants(
    m01_result: PAMPSResult,
    m02_result: PAMPSResult,
    table: CombinationCoverageTable,
    memberships: dict[str, ScenarioMembershipMatrix],
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Verify coverage bounds, no-overlap-inflation, min<=mean<=max, and exact optimality."""
    # 1. Coverage bounds [0, 1] and min <= mean <= max
    bounds_ok = True
    mean_order_ok = True
    for res in (m01_result, m02_result):
        vals = list(res.scenario_weighted_coverage.values())
        if not all(-tol <= v <= 1.0 + tol for v in vals):
            bounds_ok = False
        if not (min(vals) - tol <= res.mean_coverage <= max(vals) + tol):
            mean_order_ok = False

    # 2. No overlap inflation: union coverage <= sum of individual pattern weighted supports
    no_inflation_ok = True
    for res in (m01_result, m02_result):
        for sid, union_cov in res.scenario_weighted_coverage.items():
            mm = memberships[sid]
            total_w = mm.total_population
            ind_sum = sum(
                float(mm.populations[mm.masks[mm.index_of(p)]].sum()) / total_w
                for p in res.selected_patterns
            )
            if union_cov > ind_sum + tol:
                no_inflation_ok = False

    # 3. M01 optimality & M02 optimality across all feasible combinations in `table`
    all_means = [
        sum(covs.values()) / len(covs) for covs in table.coverage_by_combo.values()
    ]
    all_worsts = [min(covs.values()) for covs in table.coverage_by_combo.values()]
    m01_optimal = m01_result.mean_coverage >= max(all_means) - tol
    m02_optimal = m02_result.worst_case_coverage >= max(all_worsts) - tol

    # 4. Cross-method training optimality guarantees
    m01_ge_m02_mean = m01_result.mean_coverage >= m02_result.mean_coverage - tol
    m02_ge_m01_worst = m02_result.worst_case_coverage >= m01_result.worst_case_coverage - tol

    return {
        "partition_id": m01_result.partition_id,
        "bounds_in_0_1": bounds_ok,
        "min_le_mean_le_max": mean_order_ok,
        "no_overlap_inflation": no_inflation_ok,
        "m01_global_mean_optimal": m01_optimal,
        "m02_global_worst_optimal": m02_optimal,
        "m01_mean_ge_m02_mean": m01_ge_m02_mean,
        "m02_worst_ge_m01_worst": m02_ge_m01_worst,
        "all_invariants_passed": all(
            [
                bounds_ok,
                mean_order_ok,
                no_inflation_ok,
                m01_optimal,
                m02_optimal,
                m01_ge_m02_mean,
                m02_ge_m01_worst,
            ]
        ),
    }
