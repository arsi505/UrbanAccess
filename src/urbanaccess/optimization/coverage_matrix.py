"""Shared combination-by-scenario population coverage table for PAMPS."""

import itertools
import time
from dataclasses import dataclass

from urbanaccess.baselines.enumeration import canonical_selection_sort
from urbanaccess.baselines.membership import ScenarioMembershipMatrix
from urbanaccess.evaluation import weighted_union_coverage
from urbanaccess.mining.candidate_pool import CandidatePool


@dataclass(frozen=True)
class CombinationCoverageTable:
    """Reusable C(|P|, k) x |Theta| table of population-weighted union coverages."""

    partition_id: str
    scenario_ids: tuple[str, ...]
    combinations: tuple[tuple[tuple[str, ...], ...], ...]
    coverage_by_combo: dict[tuple[tuple[str, ...], ...], dict[str, float]]
    vocab_index: dict[str, int]
    compute_time_ms: float


def build_combination_coverage_table(
    candidate_pool: CandidatePool,
    memberships: dict[str, ScenarioMembershipMatrix],
    scenarios: list[str],
    budget: int,
) -> CombinationCoverageTable:
    """Precompute population-weighted union coverage for every feasible k-combination."""
    t0 = time.perf_counter()
    if not scenarios:
        raise ValueError("scenarios must not be empty.")
    missing_scens = [s for s in scenarios if s not in memberships]
    if missing_scens:
        raise ValueError(f"Missing memberships for scenarios: {missing_scens}")
    if budget < 0:
        raise ValueError(f"Selection budget must be nonnegative, got {budget}")

    vocab = memberships[scenarios[0]].vocabulary
    v_idx = {it: i for i, it in enumerate(vocab)}

    if budget == 0:
        zero_cov = {sid: 0.0 for sid in scenarios}
        return CombinationCoverageTable(
            partition_id=candidate_pool.partition_id,
            scenario_ids=tuple(scenarios),
            combinations=((),),
            coverage_by_combo={(): zero_cov},
            vocab_index=v_idx,
            compute_time_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )

    combos = tuple(
        canonical_selection_sort(combo, v_idx)
        for combo in itertools.combinations(candidate_pool.candidates, budget)
    )
    coverage_by_combo: dict[tuple[tuple[str, ...], ...], dict[str, float]] = {}

    for combo in combos:
        per_scen: dict[str, float] = {}
        for sid in scenarios:
            mm = memberships[sid]
            per_scen[sid] = weighted_union_coverage(
                mm.masks_for_selection(combo), mm.populations
            )
        coverage_by_combo[combo] = per_scen

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return CombinationCoverageTable(
        partition_id=candidate_pool.partition_id,
        scenario_ids=tuple(scenarios),
        combinations=combos,
        coverage_by_combo=coverage_by_combo,
        vocab_index=v_idx,
        compute_time_ms=round(elapsed_ms, 4),
    )
