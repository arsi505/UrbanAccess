"""Detailed statistical analysis of E09 matched ablations and M01-vs-M02 agreement."""

from typing import Any

import pandas as pd

from urbanaccess.experimentation.ablation import ABLATION_PAIRS
from urbanaccess.statistics.bootstrap import block_bootstrap_paired_diff
from urbanaccess.statistics.effect_sizes import compute_paired_effect_sizes
from urbanaccess.statistics.paired_comparisons import compute_paired_comparison


def analyze_matched_ablations_statistically(
    primary_city_df: pd.DataFrame,
    seed: int = 42,
    n_resamples: int = 10000,
) -> list[dict[str, Any]]:
    """Compute paired diffs, effect sizes, and block-bootstrap CIs for Ablations A-G."""
    rows: list[dict[str, Any]] = []
    for abl_id, m_a, m_b, factor in ABLATION_PAIRS:
        df_a = primary_city_df[primary_city_df["method_id"] == m_a]
        df_b = primary_city_df[primary_city_df["method_id"] == m_b]
        for metric, lower_better in [
            ("worst_coverage", False),
            ("mean_coverage", False),
            ("mean_pairwise_redundancy", True),
        ]:
            comp, diffs = compute_paired_comparison(
                df_a, df_b, "city_id", metric, lower_is_better=lower_better
            )
            eff = compute_paired_effect_sizes(diffs, comp["mean_b"], lower_is_better=lower_better)
            boot = block_bootstrap_paired_diff(
                df_a,
                df_b,
                unit_col="city_id",
                block_col="eval_group",
                metric_col=metric,
                n_resamples=n_resamples,
                seed=seed,
            )
            rows.append(
                {
                    "ablation_id": abl_id,
                    "method_a": m_a,
                    "method_b": m_b,
                    "metric": metric,
                    "varied_factor": factor,
                    **comp,
                    **eff,
                    "ci_lower_95": boot["ci_lower"],
                    "ci_upper_95": boot["ci_upper"],
                }
            )
    return rows


def analyze_mean_worst_sensitivity(mw_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize M01 vs M02 agreement and held-out differences across all configs."""
    rows: list[dict[str, Any]] = []
    for (exp_grp, cfg_id), grp in mw_df.groupby(["experiment_group", "config_id"], sort=True):
        n_folds = int(len(grp))
        n_agree = int(grp["exact_selection_agreement"].sum())
        rows.append(
            {
                "experiment_group": exp_grp,
                "config_id": cfg_id,
                "n_folds": n_folds,
                "n_identical_selections": n_agree,
                "n_differing_selections": n_folds - n_agree,
                "agreement_rate": n_agree / n_folds if n_folds > 0 else 0.0,
                "mean_heldout_worst_diff_m02_minus_m01": float(
                    grp["heldout_worst_diff_m02_minus_m01"].mean()
                ),
                "mean_heldout_mean_diff_m02_minus_m01": float(
                    grp["heldout_mean_diff_m02_minus_m01"].mean()
                ),
            }
        )
    return pd.DataFrame(rows)
