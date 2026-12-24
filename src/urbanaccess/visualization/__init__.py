"""UrbanAccess D09 publication-quality visualization and academic table package."""

from urbanaccess.visualization.ablation_plots import generate_f14_matched_ablations
from urbanaccess.visualization.architecture_diagram import generate_f01_architecture
from urbanaccess.visualization.benchmark_plots import (
    generate_f06_primary_benchmark,
    generate_f07_coverage_and_redundancy,
    generate_f16_representative_patterns,
)
from urbanaccess.visualization.geographical_plots import (
    generate_f02_geographical_distribution,
    generate_f03_deficiency_distributions,
)
from urbanaccess.visualization.mining_plots import (
    generate_f04_pattern_support_heatmap,
    generate_f05_mining_performance,
)
from urbanaccess.visualization.sensitivity_plots import (
    generate_f10_transport_mode_sensitivity,
    generate_f11_travel_time_sensitivity,
    generate_f12_percentile_and_ties_sensitivity,
    generate_f13_pattern_length_budget,
    generate_f15_mean_worst_agreement,
)
from urbanaccess.visualization.statistical_plots import (
    generate_f08_city_paired_differences,
    generate_f09_effect_sizes_forest,
    generate_f17_pareto_diagnostics,
)
from urbanaccess.visualization.table_export import generate_all_tables

__all__ = [
    "generate_f01_architecture",
    "generate_f02_geographical_distribution",
    "generate_f03_deficiency_distributions",
    "generate_f04_pattern_support_heatmap",
    "generate_f05_mining_performance",
    "generate_f06_primary_benchmark",
    "generate_f07_coverage_and_redundancy",
    "generate_f08_city_paired_differences",
    "generate_f09_effect_sizes_forest",
    "generate_f10_transport_mode_sensitivity",
    "generate_f11_travel_time_sensitivity",
    "generate_f12_percentile_and_ties_sensitivity",
    "generate_f13_pattern_length_budget",
    "generate_f14_matched_ablations",
    "generate_f15_mean_worst_agreement",
    "generate_f16_representative_patterns",
    "generate_f17_pareto_diagnostics",
    "generate_all_tables",
]
