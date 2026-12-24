"""Exploratory paired hypothesis tests with explicit assumption tracking."""

from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon


def run_exploratory_paired_tests(
    diffs: np.ndarray,
    comparison_id: str,
    unit_label: str = "geographical_group",
    tol: float = 1e-12,
) -> list[dict[str, Any]]:
    """Run exploratory Wilcoxon signed-rank and exact sign tests on paired differences."""
    nz = diffs[np.abs(diffs) > tol]
    n_total = int(len(diffs))
    n_nonzero = int(len(nz))

    if n_nonzero == 0:
        return [
            {
                "comparison_id": comparison_id,
                "test_name": "wilcoxon_signed_rank",
                "experimental_unit": unit_label,
                "n_total": n_total,
                "n_nonzero": 0,
                "statistic": np.nan,
                "raw_p_value": np.nan,
                "status": "not_performed_exact_zero_differences",
                "qualification": "exploratory_cv_dependence_caveat",
            },
            {
                "comparison_id": comparison_id,
                "test_name": "paired_sign_test",
                "experimental_unit": unit_label,
                "n_total": n_total,
                "n_nonzero": 0,
                "statistic": np.nan,
                "raw_p_value": np.nan,
                "status": "not_performed_exact_zero_differences",
                "qualification": "exploratory_cv_dependence_caveat",
            },
        ]

    w_stat, w_p = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
    n_pos = int(np.sum(nz > 0))
    sign_res = binomtest(n_pos, n=n_nonzero, p=0.5, alternative="two-sided")

    return [
        {
            "comparison_id": comparison_id,
            "test_name": "wilcoxon_signed_rank",
            "experimental_unit": unit_label,
            "n_total": n_total,
            "n_nonzero": n_nonzero,
            "statistic": float(w_stat),
            "raw_p_value": float(w_p),
            "status": "computed_exploratory",
            "qualification": "exploratory_cv_dependence_caveat",
        },
        {
            "comparison_id": comparison_id,
            "test_name": "paired_sign_test",
            "experimental_unit": unit_label,
            "n_total": n_total,
            "n_nonzero": n_nonzero,
            "statistic": float(n_pos),
            "raw_p_value": float(sign_res.pvalue),
            "status": "computed_exploratory",
            "qualification": "exploratory_cv_dependence_caveat",
        },
    ]
