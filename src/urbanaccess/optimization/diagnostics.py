"""Combination-level diagnostics and nondominated frontier analysis for PAMPS."""

from typing import Any

from urbanaccess.baselines.membership import ScenarioMembershipMatrix
from urbanaccess.evaluation import mean_pairwise_weighted_redundancy
from urbanaccess.optimization.coverage_matrix import CombinationCoverageTable
from urbanaccess.optimization.objectives import (
    compute_mean_objective,
    compute_worst_case_objective,
)
from urbanaccess.optimization.types import PAMPSResult


def build_combination_diagnostics(
    table: CombinationCoverageTable,
    memberships: dict[str, ScenarioMembershipMatrix],
    m01_result: PAMPSResult,
    m02_result: PAMPSResult,
    nominal_scenario: str,
    tol: float = 1e-12,
) -> list[dict[str, Any]]:
    """Build full combination-level diagnostics including dominance and optimality flags."""
    nom_mm = memberships[nominal_scenario]
    combos = list(table.combinations)
    scenarios = list(table.scenario_ids)

    # Precompute mean and worst-case for all combos
    metrics: list[tuple[tuple[tuple[str, ...], ...], dict[str, float], float, float]] = []
    for combo in combos:
        covs = table.coverage_by_combo[combo]
        mean_v = compute_mean_objective(covs)
        worst_v, _ = compute_worst_case_objective(covs, tol=tol)
        metrics.append((combo, covs, mean_v, worst_v))

    rows: list[dict[str, Any]] = []
    for i, (combo, covs, mean_v, worst_v) in enumerate(metrics):
        # Check Pareto dominance across all scenarios in `scenarios`
        is_dominated = False
        for j, (_, other_covs, _, _) in enumerate(metrics):
            if i == j:
                continue
            geq_all = all(other_covs[s] >= covs[s] - tol for s in scenarios)
            gt_one = any(other_covs[s] > covs[s] + tol for s in scenarios)
            if geq_all and gt_one:
                is_dominated = True
                break

        red = mean_pairwise_weighted_redundancy(
            nom_mm.masks_for_selection(combo), nom_mm.populations
        )
        rows.append(
            {
                "partition_id": table.partition_id,
                "selected_patterns": " ; ".join(" + ".join(p) for p in combo),
                **{f"cov_{s}": covs[s] for s in scenarios},
                "mean_coverage": mean_v,
                "worst_case_coverage": worst_v,
                "nominal_pairwise_redundancy": red,
                "is_mean_optimal": abs(mean_v - m01_result.objective_value) <= tol,
                "is_worst_optimal": abs(worst_v - m02_result.objective_value) <= tol,
                "is_selected_m01": combo == m01_result.selected_patterns,
                "is_selected_m02": combo == m02_result.selected_patterns,
                "is_dominated": is_dominated,
                "is_nondominated": not is_dominated,
            }
        )
    return rows
