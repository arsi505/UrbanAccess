"""Phase D10 full testing and reproducibility verification package."""

from urbanaccess.reproducibility.artifact_comparison import (
    compute_corrected_mean_worst_agreement,
    export_corrected_t09_tables,
    reconcile_d08_statistics,
    reconcile_d09_figures_and_tables,
)
from urbanaccess.reproducibility.canonical_comparison import (
    EXPECTED_CANONICAL_SHA256,
    NumericalPolicy,
    compare_all_81_scenarios,
    compare_canonical_dataset,
    verify_geographical_partitions,
)
from urbanaccess.reproducibility.claim_validation import (
    audit_repository_portability,
    validate_scientific_claims,
)
from urbanaccess.reproducibility.environment import (
    check_current_imports,
    get_git_revision,
    verify_python_environment,
)
from urbanaccess.reproducibility.experiment_reconciliation import (
    reconcile_algorithm_audits,
    reconcile_d07_experiments,
)
from urbanaccess.reproducibility.integrity import verify_frozen_manifests, verify_raw_datasets
from urbanaccess.reproducibility.pipeline import run_d10_verification
from urbanaccess.reproducibility.workspace import (
    VerificationWorkspace,
    snapshot_directory_hashes,
    verify_original_preservation,
)

__all__ = [
    "EXPECTED_CANONICAL_SHA256",
    "NumericalPolicy",
    "VerificationWorkspace",
    "audit_repository_portability",
    "check_current_imports",
    "compare_all_81_scenarios",
    "compare_canonical_dataset",
    "compute_corrected_mean_worst_agreement",
    "export_corrected_t09_tables",
    "get_git_revision",
    "reconcile_algorithm_audits",
    "reconcile_d07_experiments",
    "reconcile_d08_statistics",
    "reconcile_d09_figures_and_tables",
    "run_d10_verification",
    "snapshot_directory_hashes",
    "validate_scientific_claims",
    "verify_frozen_manifests",
    "verify_geographical_partitions",
    "verify_original_preservation",
    "verify_python_environment",
    "verify_raw_datasets",
]
