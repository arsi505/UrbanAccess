"""UrbanAccess shared coverage, aggregation, and held-out evaluation engine."""

from urbanaccess.evaluation.aggregation import (
    aggregate_by_geographical_group,
    compute_all_aggregations,
    compute_city_scenario_metrics,
)
from urbanaccess.evaluation.comparisons import compare_methods_paired
from urbanaccess.evaluation.heldout import evaluate_frozen_selection
from urbanaccess.evaluation.primitives import (
    city_macro_average_coverage,
    mean_pairwise_weighted_redundancy,
    mean_scenario_coverage,
    ordinary_itemset_support,
    pairwise_weighted_redundancy,
    unweighted_union_coverage,
    weighted_itemset_support,
    weighted_union_coverage,
    worst_case_scenario_coverage,
)
from urbanaccess.evaluation.random_expectation import evaluate_exact_random_expectation
from urbanaccess.evaluation.validation import validate_heldout_evaluation_inputs

__all__ = [
    "aggregate_by_geographical_group",
    "city_macro_average_coverage",
    "compare_methods_paired",
    "compute_all_aggregations",
    "compute_city_scenario_metrics",
    "evaluate_exact_random_expectation",
    "evaluate_frozen_selection",
    "mean_pairwise_weighted_redundancy",
    "mean_scenario_coverage",
    "ordinary_itemset_support",
    "pairwise_weighted_redundancy",
    "unweighted_union_coverage",
    "validate_heldout_evaluation_inputs",
    "weighted_itemset_support",
    "weighted_union_coverage",
    "worst_case_scenario_coverage",
]
