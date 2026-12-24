"""Matched ablation studies (E09), M01-M02 agreement, and failure-case inventory."""

from typing import Any

import pandas as pd

from urbanaccess.evaluation import compare_methods_paired

ABLATION_PAIRS = [
    (
        "A_pop_weight_in_ranking",
        "B03_weighted_support_ranking",
        "B02_support_ranking",
        "Nominal scenario & candidate pool held constant; varies population weighting.",
    ),
    (
        "B_collective_coverage_single_scenario",
        "B04_single_scenario_exact",
        "B03_weighted_support_ranking",
        "Nominal weighted support vs nominal exact union coverage; isolates overlap handling.",
    ),
    (
        "C_collective_multiscenario_selection",
        "M01_pamps_mean",
        "B03_weighted_support_ranking__mean_weighted_support",
        "Mean-weighted support ranking vs PAMPS-Mean; isolates union coverage.",
    ),
    (
        "D_pop_weight_in_mean_optimization",
        "M01_pamps_mean",
        "B05_unweighted_multiscenario_exact",
        "Unweighted vs population-weighted mean-scenario exact coverage.",
    ),
    (
        "E_pop_weight_in_worst_optimization",
        "M02_pamps_worst",
        "B05_unweighted_multiscenario_exact__worst_case",
        "Unweighted vs population-weighted worst-case exact coverage.",
    ),
    (
        "F_multiscenario_vs_single_scenario",
        "M01_pamps_mean",
        "B04_single_scenario_exact",
        "Single-scenario vs multi-scenario exact population coverage.",
    ),
    (
        "G_mean_vs_worst_objective",
        "M02_pamps_worst",
        "M01_pamps_mean",
        "PAMPS-Worst vs PAMPS-Mean objective choice.",
    ),
]


def compute_ablation_results(primary_city_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute all 7 matched ablation comparisons on city-level 47-fold results."""
    rows: list[dict[str, Any]] = []
    for abl_id, m_a, m_b, factor in ABLATION_PAIRS:
        df_a = primary_city_df[primary_city_df["method_id"] == m_a]
        df_b = primary_city_df[primary_city_df["method_id"] == m_b]
        for metric in ("worst_coverage", "mean_coverage", "mean_pairwise_redundancy"):
            comp = compare_methods_paired(df_a, df_b, metric_col=metric)
            rows.append(
                {
                    "ablation_id": abl_id,
                    "method_a": m_a,
                    "method_b": m_b,
                    "metric": metric,
                    "n_cities": comp["n_cities"],
                    "mean_diff_pct_pts": round(comp["mean_diff"] * 100.0, 4),
                    "median_diff_pct_pts": round(comp["median_diff"] * 100.0, 4),
                    "wins_a_over_b": comp["wins"],
                    "ties": comp["ties"],
                    "losses_a_vs_b": comp["losses"],
                    "varied_factor": factor,
                }
            )
    return rows


def analyze_mean_worst_agreement(
    all_train_df: pd.DataFrame,
    all_city_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Compare M01_pamps_mean vs M02_pamps_worst across every config and fold."""
    m1_tr = all_train_df[all_train_df["method_id"] == "M01_pamps_mean"]
    m2_tr = all_train_df[all_train_df["method_id"] == "M02_pamps_worst"]
    merged_tr = pd.merge(
        m1_tr,
        m2_tr,
        on=["experiment_group", "config_id", "fold_id"],
        suffixes=("_m01", "_m02"),
    )

    rows: list[dict[str, Any]] = []
    for _, r in merged_tr.iterrows():
        cfg = str(r["config_id"])
        fid = str(r["fold_id"])
        c_sub = all_city_df[(all_city_df["config_id"] == cfg) & (all_city_df["fold_id"] == fid)]
        c_m1 = c_sub[c_sub["method_id"] == "M01_pamps_mean"]
        c_m2 = c_sub[c_sub["method_id"] == "M02_pamps_worst"]
        hw_diff = (
            float(c_m2["worst_coverage"].mean() - c_m1["worst_coverage"].mean())
            if len(c_m1) > 0 and len(c_m2) > 0
            else float("nan")
        )
        hm_diff = (
            float(c_m2["mean_coverage"].mean() - c_m1["mean_coverage"].mean())
            if len(c_m1) > 0 and len(c_m2) > 0
            else float("nan")
        )
        rows.append(
            {
                "experiment_group": r["experiment_group"],
                "config_id": cfg,
                "fold_id": fid,
                "m01_selected": r["selected_patterns_m01"],
                "m02_selected": r["selected_patterns_m02"],
                "exact_selection_agreement": r["selected_patterns_m01"]
                == r["selected_patterns_m02"],
                "m01_ties": r["optimal_tie_count_m01"],
                "m02_ties": r["optimal_tie_count_m02"],
                "heldout_worst_diff_m02_minus_m01": hw_diff,
                "heldout_mean_diff_m02_minus_m01": hm_diff,
            }
        )
    return rows


def extract_failure_cases(
    primary_city_df: pd.DataFrame,
    feasibility_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Inventory negative outcomes, losses vs baselines, and infeasible configs."""
    rows: list[dict[str, Any]] = []
    m01 = primary_city_df[primary_city_df["method_id"] == "M01_pamps_mean"]
    for base in (
        "B02_support_ranking",
        "B04_single_scenario_exact",
        "B05_unweighted_multiscenario_exact",
    ):
        b_df = primary_city_df[primary_city_df["method_id"] == base]
        merged = pd.merge(m01, b_df, on="city_id", suffixes=("_m01", "_base"))
        losses = merged[merged["worst_coverage_m01"] < merged["worst_coverage_base"] - 1e-12]
        for _, r in losses.iterrows():
            rows.append(
                {
                    "failure_type": f"M01_underperforms_{base}",
                    "city_id": r["city_id"],
                    "config_id": r["config_id_m01"],
                    "m01_worst": r["worst_coverage_m01"],
                    "baseline_worst": r["worst_coverage_base"],
                    "delta": r["worst_coverage_m01"] - r["worst_coverage_base"],
                }
            )

    infeas = feasibility_df[~feasibility_df["feasibility_status"].str.startswith("feasible")]
    for cfg_id, grp in infeas.groupby("config_id"):
        rows.append(
            {
                "failure_type": "infeasible_configuration",
                "city_id": "ALL_FOLDS",
                "config_id": cfg_id,
                "m01_worst": float("nan"),
                "baseline_worst": float("nan"),
                "delta": float(len(grp)),
            }
        )
    return rows
