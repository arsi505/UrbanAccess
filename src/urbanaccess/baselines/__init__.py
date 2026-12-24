"""UrbanAccess Phase D04 benchmark pattern selection suite (B01-B05)."""

from urbanaccess.baselines.enumeration import (
    canonical_pattern_key,
    canonical_selection_key,
    canonical_selection_sort,
    compute_candidate_pool_hash,
    exact_enumerate_k_subsets,
)
from urbanaccess.baselines.membership import (
    ScenarioMembershipMatrix,
    build_membership_matrix,
    build_multi_scenario_memberships,
)
from urbanaccess.baselines.random_selection import exact_random_expectation, select_random
from urbanaccess.baselines.registry import select_patterns
from urbanaccess.baselines.single_scenario import select_single_scenario_exact
from urbanaccess.baselines.support_ranking import select_by_support_ranking
from urbanaccess.baselines.types import BenchmarkResult
from urbanaccess.baselines.unweighted_multiscenario import select_unweighted_multiscenario_exact
from urbanaccess.baselines.validation import (
    check_selection_feasibility,
    compute_scenario_coverages,
    validate_benchmark_result,
)
from urbanaccess.baselines.weighted_support import select_by_weighted_support_ranking

__all__ = [
    "BenchmarkResult",
    "ScenarioMembershipMatrix",
    "build_membership_matrix",
    "build_multi_scenario_memberships",
    "canonical_pattern_key",
    "canonical_selection_key",
    "canonical_selection_sort",
    "check_selection_feasibility",
    "compute_candidate_pool_hash",
    "compute_scenario_coverages",
    "exact_enumerate_k_subsets",
    "exact_random_expectation",
    "select_by_support_ranking",
    "select_by_weighted_support_ranking",
    "select_patterns",
    "select_random",
    "select_single_scenario_exact",
    "select_unweighted_multiscenario_exact",
    "validate_benchmark_result",
]
