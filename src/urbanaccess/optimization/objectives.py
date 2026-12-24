"""Population-weighted multi-scenario objective functions for PAMPS."""

import math

from urbanaccess.evaluation import mean_scenario_coverage, worst_case_scenario_coverage


def compute_mean_objective(per_scenario_coverage: dict[str, float]) -> float:
    """Compute M01 arithmetic mean of population-weighted scenario coverages."""
    return mean_scenario_coverage(per_scenario_coverage)


def compute_worst_case_objective(
    per_scenario_coverage: dict[str, float],
    tol: float = 1e-12,
) -> tuple[float, tuple[str, ...]]:
    """Compute M02 minimum scenario coverage and all scenarios tied for the minimum."""
    worst_val = worst_case_scenario_coverage(per_scenario_coverage)
    if math.isnan(worst_val):
        return math.nan, ()
    tied_scenarios = tuple(
        sorted(sid for sid, val in per_scenario_coverage.items() if abs(val - worst_val) <= tol)
    )
    return worst_val, tied_scenarios
