"""Unified benchmark selection registry and dispatch interface."""

from typing import Any

from urbanaccess.baselines.membership import ScenarioMembershipMatrix
from urbanaccess.baselines.random_selection import select_random
from urbanaccess.baselines.single_scenario import select_single_scenario_exact
from urbanaccess.baselines.support_ranking import select_by_support_ranking
from urbanaccess.baselines.types import BenchmarkResult
from urbanaccess.baselines.unweighted_multiscenario import select_unweighted_multiscenario_exact
from urbanaccess.baselines.weighted_support import select_by_weighted_support_ranking
from urbanaccess.mining.candidate_pool import CandidatePool


def select_patterns(
    method_id: str,
    candidate_pool: CandidatePool,
    memberships: dict[str, ScenarioMembershipMatrix],
    scenarios: list[str],
    budget: int,
    config: dict[str, Any] | None = None,
) -> BenchmarkResult:
    """Unified benchmark selection interface for B01-B05."""
    cfg = config or {}
    nominal = str(cfg.get("nominal_scenario", scenarios[0]))
    variant = cfg.get("variant")

    if method_id == "B01_random":
        seed = int(cfg.get("seed", 42))
        return select_random(
            candidate_pool, memberships, scenarios, budget, seed=seed, nominal_scenario=nominal
        )
    if method_id == "B02_support_ranking":
        return select_by_support_ranking(
            candidate_pool,
            memberships,
            scenarios,
            budget,
            nominal_scenario=nominal,
            variant=str(variant or "nominal"),
        )
    if method_id == "B03_weighted_support_ranking":
        return select_by_weighted_support_ranking(
            candidate_pool,
            memberships,
            scenarios,
            budget,
            nominal_scenario=nominal,
            variant=str(variant or "nominal"),
        )
    if method_id == "B04_single_scenario_exact":
        return select_single_scenario_exact(
            candidate_pool, memberships, scenarios, budget, nominal_scenario=nominal
        )
    if method_id == "B05_unweighted_multiscenario_exact":
        return select_unweighted_multiscenario_exact(
            candidate_pool,
            memberships,
            scenarios,
            budget,
            variant=str(variant or "mean"),
        )
    if method_id == "M01_pamps_mean":
        from urbanaccess.optimization.pamps_mean import select_pamps_mean

        return select_pamps_mean(
            candidate_pool, memberships, scenarios, budget
        ).to_benchmark_result()
    if method_id == "M02_pamps_worst":
        from urbanaccess.optimization.pamps_worst import select_pamps_worst

        return select_pamps_worst(
            candidate_pool, memberships, scenarios, budget
        ).to_benchmark_result()
    raise ValueError(f"Unknown selection method_id: {method_id}")
