"""UrbanAccess Phase D08 statistical analysis and scientific interpretation package."""

from urbanaccess.statistics.ablation_analysis import (
    analyze_matched_ablations_statistically,
    analyze_mean_worst_sensitivity,
)
from urbanaccess.statistics.bootstrap import block_bootstrap_paired_diff
from urbanaccess.statistics.claim_registry import (
    build_rq_assessments,
    build_scientific_claim_registry,
)
from urbanaccess.statistics.descriptive import compute_descriptive_stats
from urbanaccess.statistics.effect_sizes import compute_paired_effect_sizes
from urbanaccess.statistics.failure_analysis import investigate_negative_cities
from urbanaccess.statistics.geographical_groups import aggregate_city_results_to_groups
from urbanaccess.statistics.hypothesis_tests import run_exploratory_paired_tests
from urbanaccess.statistics.multiplicity import holm_bonferroni_adjust
from urbanaccess.statistics.paired_comparisons import compute_paired_comparison
from urbanaccess.statistics.sensitivity_analysis import (
    summarize_e02_performance,
    summarize_sensitivity_by_config,
)
from urbanaccess.statistics.validation import (
    build_statistical_assumptions_table,
    reconcile_d07_inventory,
)

__all__ = [
    "aggregate_city_results_to_groups",
    "analyze_matched_ablations_statistically",
    "analyze_mean_worst_sensitivity",
    "block_bootstrap_paired_diff",
    "build_rq_assessments",
    "build_scientific_claim_registry",
    "build_statistical_assumptions_table",
    "compute_descriptive_stats",
    "compute_paired_comparison",
    "compute_paired_effect_sizes",
    "holm_bonferroni_adjust",
    "investigate_negative_cities",
    "reconcile_d07_inventory",
    "run_exploratory_paired_tests",
    "summarize_e02_performance",
    "summarize_sensitivity_by_config",
]
