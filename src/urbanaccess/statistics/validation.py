"""D07 inventory reconciliation and statistical assumption audits."""

from typing import Any

import pandas as pd


def reconcile_d07_inventory(
    inv_df: pd.DataFrame,
    train_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Reconcile all 5,609 planned D07 inventory entries against actual terminal states."""
    planned_total = int(len(inv_df))
    feasible_runs = int((train_df["feasibility_status"] == "feasible").sum())
    infeasible_runs = int(
        (train_df["feasibility_status"] == "infeasible_insufficient_candidates").sum()
    )
    reused_e04 = int((inv_df["experiment_group"] == "E04").sum())
    non_selection = int(inv_df["experiment_group"].isin(["E01", "E02", "E09"]).sum())
    accounted = feasible_runs + infeasible_runs + reused_e04 + non_selection

    return [
        {"category": "Completed feasible training-selection runs", "count": feasible_runs},
        {
            "category": "Scientifically justified infeasibility (E08_len4_k2)",
            "count": infeasible_runs,
        },
        {"category": "Reused computation (E04 shares E03_E04 primary runs)", "count": reused_e04},
        {"category": "Non-selection experiments (E01, E02, E09)", "count": non_selection},
        {"category": "Missing or failed runs", "count": planned_total - accounted},
        {"category": "Total planned inventory", "count": planned_total},
    ]


def build_statistical_assumptions_table() -> list[dict[str, str]]:
    """Document formal assumptions and validity caveats for every statistical procedure."""
    return [
        {
            "procedure": "Descriptive statistics (mean, median, quartiles, IQR)",
            "experimental_unit": "49 cities / 47 geographical groups",
            "assumptions": "Valid alignment and non-missing denominators",
            "satisfied": "Yes (0 missing primary values)",
        },
        {
            "procedure": "Geographical-group block bootstrap (10,000 resamples)",
            "experimental_unit": "47 geographical connected-component blocks",
            "assumptions": "Conditional resampling of saved held-out fold outcomes",
            "satisfied": "Conditional only (does not retrain models or remove CV fold overlap)",
        },
        {
            "procedure": "Paired Wilcoxon signed-rank & exact sign tests",
            "experimental_unit": "47 geographical groups",
            "assumptions": "Independence/exchangeability of paired differences across units",
            "satisfied": "Partially violated (overlapping CV training sets; labeled exploratory)",
        },
        {
            "procedure": "Holm-Bonferroni multiple-comparison adjustment",
            "experimental_unit": "Secondary comparison family",
            "assumptions": "Controls family-wise error rate under arbitrary dependence",
            "satisfied": "Yes (distribution-free step-down adjustment)",
        },
    ]
