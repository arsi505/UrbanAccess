"""UrbanAccess Phase D07 comprehensive experiment orchestration package."""

from urbanaccess.experimentation.ablation import (
    analyze_mean_worst_agreement,
    compute_ablation_results,
    extract_failure_cases,
)
from urbanaccess.experimentation.aggregation import summarize_benchmark_table
from urbanaccess.experimentation.checkpointing import CheckpointManager
from urbanaccess.experimentation.configuration import (
    ScenarioDatasetCache,
    build_training_pool_and_memberships,
    dispatch_method_selection,
)
from urbanaccess.experimentation.inventory import build_experiment_inventory
from urbanaccess.experimentation.protocol import load_frozen_protocol
from urbanaccess.experimentation.runner import run_d07_experiments

__all__ = [
    "CheckpointManager",
    "ScenarioDatasetCache",
    "analyze_mean_worst_agreement",
    "build_experiment_inventory",
    "build_training_pool_and_memberships",
    "compute_ablation_results",
    "dispatch_method_selection",
    "extract_failure_cases",
    "load_frozen_protocol",
    "run_d07_experiments",
    "summarize_benchmark_table",
]
