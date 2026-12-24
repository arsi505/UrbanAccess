"""M01: PAMPS Mean — exact mean-scenario population coverage optimization."""

from urbanaccess.baselines.membership import ScenarioMembershipMatrix
from urbanaccess.mining.candidate_pool import CandidatePool
from urbanaccess.optimization.coverage_matrix import CombinationCoverageTable
from urbanaccess.optimization.exact_selection import select_pamps_exact
from urbanaccess.optimization.types import PAMPSResult


def select_pamps_mean(
    candidate_pool: CandidatePool,
    memberships: dict[str, ScenarioMembershipMatrix],
    scenarios: list[str],
    budget: int,
    coverage_table: CombinationCoverageTable | None = None,
    tol: float = 1e-12,
) -> PAMPSResult:
    """Select k patterns maximizing arithmetic mean of weighted union coverage."""
    return select_pamps_exact(
        mode="mean",
        candidate_pool=candidate_pool,
        memberships=memberships,
        scenarios=scenarios,
        budget=budget,
        coverage_table=coverage_table,
        tol=tol,
    )
