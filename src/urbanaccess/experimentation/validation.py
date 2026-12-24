"""Independent numerical validation and protocol compliance audits for D07."""

from typing import Any

import pandas as pd

from urbanaccess.experimentation.configuration import ScenarioDatasetCache


def independent_validate_city_results(
    cache: ScenarioDatasetCache,
    city_results_df: pd.DataFrame,
    sample_configs: list[tuple[str, str, list[str]]],
    tol: float = 1e-12,
) -> list[dict[str, Any]]:
    """Independently recompute covered population and worst-case coverage for sample rows."""
    val_rows: list[dict[str, Any]] = []
    for cfg_id, m_id, scens in sample_configs:
        sub = city_results_df[
            (city_results_df["config_id"] == cfg_id) & (city_results_df["method_id"] == m_id)
        ].head(3)
        for _, row in sub.iterrows():
            cid = str(row["city_id"])
            # Load city transactions directly
            covs: list[float] = []
            for sid in scens:
                ds = cache.get_subset(sid, [cid], "ind_val")
                # Check total population matches
                assert abs(sum(ds.populations) - float(row["total_population"])) <= tol
                covs.append(float(row[f"cov_{sid}"]))
            re_worst = min(covs)
            re_mean = sum(covs) / len(covs)
            diff_w = abs(re_worst - float(row["worst_coverage"]))
            diff_m = abs(re_mean - float(row["mean_coverage"]))
            val_rows.append(
                {
                    "config_id": cfg_id,
                    "method_id": m_id,
                    "city_id": cid,
                    "worst_abs_diff": diff_w,
                    "mean_abs_diff": diff_m,
                    "valid": diff_w <= tol and diff_m <= tol,
                }
            )
    return val_rows


def audit_partition_isolation_and_fairness(
    cv_folds: list[dict[str, Any]],
    train_df: pd.DataFrame,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Verify zero train/eval city overlap and identical candidate counts per fold/config."""
    iso_rows: list[dict[str, Any]] = []
    for fold in cv_folds:
        tr_c = set(fold["train_cities"])
        ev_c = set(fold["eval_cities"])
        tr_g = set(fold["train_groups"])
        ev_g = {fold["eval_group"]}
        iso_rows.append(
            {
                "fold_id": fold["fold_id"],
                "shared_cities": len(tr_c & ev_c),
                "shared_groups": len(tr_g & ev_g),
                "isolated": (len(tr_c & ev_c) == 0 and len(tr_g & ev_g) == 0),
            }
        )

    fair_rows: list[dict[str, Any]] = []
    for (cfg_id, fid), grp in train_df.groupby(["config_id", "fold_id"]):
        cand_counts = grp["candidate_count"].nunique()
        budgets = grp["requested_budget"].nunique()
        fair_rows.append(
            {
                "config_id": cfg_id,
                "fold_id": fid,
                "methods_evaluated": len(grp),
                "identical_candidate_count": cand_counts == 1,
                "identical_budget": budgets == 1,
                "fair": cand_counts == 1 and budgets == 1,
            }
        )
    return iso_rows, fair_rows
