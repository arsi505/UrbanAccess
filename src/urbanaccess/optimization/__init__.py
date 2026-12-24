"""UrbanAccess Phase D05 PAMPS optimization methodology."""

from urbanaccess.optimization.coverage_matrix import (
    CombinationCoverageTable,
    build_combination_coverage_table,
)
from urbanaccess.optimization.diagnostics import build_combination_diagnostics
from urbanaccess.optimization.exact_selection import select_pamps_exact
from urbanaccess.optimization.objectives import (
    compute_mean_objective,
    compute_worst_case_objective,
)
from urbanaccess.optimization.pamps_mean import select_pamps_mean
from urbanaccess.optimization.pamps_worst import select_pamps_worst
from urbanaccess.optimization.types import PAMPSResult
from urbanaccess.optimization.verification import (
    run_independent_pamps_oracle,
    verify_pamps_mathematical_invariants,
)

__all__ = [
    "CombinationCoverageTable",
    "PAMPSResult",
    "build_combination_coverage_table",
    "build_combination_diagnostics",
    "compute_mean_objective",
    "compute_worst_case_objective",
    "run_independent_pamps_oracle",
    "select_pamps_exact",
    "select_pamps_mean",
    "select_pamps_worst",
    "verify_pamps_mathematical_invariants",
]
