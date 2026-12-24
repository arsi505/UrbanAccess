"""Run the complete UrbanAccess Phase D08 statistical analysis and interpretation."""

import json
import logging
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from urbanaccess.ingestion import sha256_file
from urbanaccess.paths import get_project_paths
from urbanaccess.statistics import (
    aggregate_city_results_to_groups,
    analyze_matched_ablations_statistically,
    analyze_mean_worst_sensitivity,
    block_bootstrap_paired_diff,
    build_rq_assessments,
    build_scientific_claim_registry,
    build_statistical_assumptions_table,
    compute_descriptive_stats,
    compute_paired_comparison,
    compute_paired_effect_sizes,
    holm_bonferroni_adjust,
    investigate_negative_cities,
    reconcile_d07_inventory,
    run_exploratory_paired_tests,
    summarize_e02_performance,
    summarize_sensitivity_by_config,
)


def _setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("urbanaccess.d08")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _get_git_revision(root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or "uncommitted_local_repo"
    except Exception:
        return "uncommitted_local_repo"


def run_d08_analysis() -> dict[str, Any]:
    """Execute Phase D08 statistical analysis on frozen D07 outputs."""
    t_start = time.perf_counter()
    paths = get_project_paths()
    logger = _setup_logger(paths.results_logs / "d08_execution.log")
    logger.info("Starting UrbanAccess Phase D08 Statistical Analysis")

    # 1. Verify frozen input hashes
    inv_path = paths.data_manifests / "d07_experiment_inventory.csv"
    city_pq = paths.results_metrics / "d07_city_scenario_results.parquet"
    train_pq = paths.results_metrics / "d07_training_selection_results.parquet"
    d07_sum_path = paths.results_audits / "d07_summary.json"

    pre_hashes = {
        "access_zip": sha256_file(paths.data_raw / "access.zip"),
        "access_metrics_csv": sha256_file(paths.data_raw / "access_metrics.csv"),
        "d07_inventory_csv": sha256_file(inv_path),
        "d07_city_parquet": sha256_file(city_pq),
        "d07_train_parquet": sha256_file(train_pq),
        "d07_summary_json": sha256_file(d07_sum_path),
    }

    inv_df = pd.read_csv(inv_path)
    city_df = pd.read_parquet(city_pq)
    train_df = pd.read_parquet(train_pq)

    # 2. Inventory reconciliation & primary validation
    recon_rows = reconcile_d07_inventory(inv_df, train_df)
    prim_7 = [
        "B01_random",
        "B02_support_ranking",
        "B03_weighted_support_ranking",
        "B04_single_scenario_exact",
        "B05_unweighted_multiscenario_exact",
        "M01_pamps_mean",
        "M02_pamps_worst",
    ]
    prim_city = city_df[
        (city_df["config_id"] == "primary_30m_p35_len2_k2") & (city_df["method_id"].isin(prim_7))
    ].copy()

    analysis_val = {
        "primary_city_method_rows": int(len(prim_city)),
        "expected_primary_rows": 343,
        "unique_cities": int(prim_city["city_id"].nunique()),
        "unique_groups": int(prim_city["eval_group"].nunique()),
        "duplicate_city_method_keys": int(
            prim_city.duplicated(subset=["city_id", "method_id"]).sum()
        ),
        "missing_worst_coverage": int(prim_city["worst_coverage"].isna().sum()),
        "valid": bool(
            len(prim_city) == 343
            and int(prim_city.duplicated(subset=["city_id", "method_id"]).sum()) == 0
        ),
    }

    # 3. Descriptive statistics (city-level & group-level)
    metric_cols = [
        "worst_coverage",
        "mean_coverage",
        "cov_walking_30m_p35",
        "cov_cycling_30m_p35",
        "cov_driving_30m_p35",
        "unweighted_worst_coverage",
        "mean_pairwise_redundancy",
    ]
    city_desc = compute_descriptive_stats(prim_city, ["method_id"], metric_cols)
    prim_group = aggregate_city_results_to_groups(prim_city, metric_cols, group_col="eval_group")
    group_desc = compute_descriptive_stats(prim_group, ["method_id"], metric_cols)
    prim_summary = city_desc[
        city_desc["metric"].isin(["worst_coverage", "mean_coverage", "mean_pairwise_redundancy"])
    ].copy()

    # 4. Paired comparisons, effect sizes, group block bootstrap, and exploratory tests
    m01_city = prim_city[prim_city["method_id"] == "M01_pamps_mean"]
    m01_grp = prim_group[prim_group["method_id"] == "M01_pamps_mean"]

    # Add B01 exact random expectation per city/group from d07_random_expectation.csv
    rand_df = pd.read_csv(paths.results_metrics / "d07_random_expectation.csv")

    paired_rows: list[dict[str, Any]] = []
    effect_rows: list[dict[str, Any]] = []
    boot_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    baselines_to_compare = [
        ("B02_support_ranking", "M01_vs_B02"),
        ("B03_weighted_support_ranking", "M01_vs_B03"),
        ("B04_single_scenario_exact", "M01_vs_B04"),
        ("B05_unweighted_multiscenario_exact", "M01_vs_B05"),
        ("M02_pamps_worst", "M02_vs_M01"),
    ]

    for other_id, comp_label in baselines_to_compare:
        df_a_c = prim_city[
            prim_city["method_id"]
            == ("M02_pamps_worst" if comp_label == "M02_vs_M01" else "M01_pamps_mean")
        ]
        df_b_c = prim_city[
            prim_city["method_id"] == ("M01_pamps_mean" if comp_label == "M02_vs_M01" else other_id)
        ]
        df_a_g = prim_group[
            prim_group["method_id"]
            == ("M02_pamps_worst" if comp_label == "M02_vs_M01" else "M01_pamps_mean")
        ]
        df_b_g = prim_group[
            prim_group["method_id"]
            == ("M01_pamps_mean" if comp_label == "M02_vs_M01" else other_id)
        ]

        for metric, lower_better in [
            ("worst_coverage", False),
            ("mean_coverage", False),
            ("mean_pairwise_redundancy", True),
        ]:
            # City-level (N=49)
            comp_c, diffs_c = compute_paired_comparison(
                df_a_c, df_b_c, "city_id", metric, lower_is_better=lower_better
            )
            eff_c = compute_paired_effect_sizes(
                diffs_c, comp_c["mean_b"], lower_is_better=lower_better
            )
            boot_c = block_bootstrap_paired_diff(
                df_a_c, df_b_c, "city_id", "eval_group", metric, n_resamples=10000, seed=42
            )
            paired_rows.append(
                {"comparison": comp_label, "unit": "city", "metric": metric, **comp_c}
            )
            effect_rows.append(
                {"comparison": comp_label, "unit": "city", "metric": metric, **eff_c}
            )
            boot_rows.append(
                {
                    "comparison": comp_label,
                    "unit": "city_block_bootstrap",
                    "metric": metric,
                    **boot_c,
                }
            )

            # Group-level (N=47)
            comp_g, diffs_g = compute_paired_comparison(
                df_a_g, df_b_g, "eval_group", metric, lower_is_better=lower_better
            )
            eff_g = compute_paired_effect_sizes(
                diffs_g, comp_g["mean_b"], lower_is_better=lower_better
            )
            boot_g = block_bootstrap_paired_diff(
                df_a_g, df_b_g, "eval_group", "eval_group", metric, n_resamples=10000, seed=42
            )
            paired_rows.append(
                {"comparison": comp_label, "unit": "geographical_group", "metric": metric, **comp_g}
            )
            effect_rows.append(
                {"comparison": comp_label, "unit": "geographical_group", "metric": metric, **eff_g}
            )
            boot_rows.append(
                {
                    "comparison": comp_label,
                    "unit": "group_block_bootstrap",
                    "metric": metric,
                    **boot_g,
                }
            )
            test_rows.extend(
                run_exploratory_paired_tests(
                    diffs_g, f"{comp_label}__{metric}", "geographical_group"
                )
            )

    # M01 vs B01 exact random expectation at geographical-group level (N=47)
    rand_grp_df = rand_df.rename(
        columns={"macro_worst_mean": "worst_coverage", "macro_mean_mean": "mean_coverage"}
    )
    for metric in ("worst_coverage", "mean_coverage"):
        comp_r, diffs_r = compute_paired_comparison(m01_grp, rand_grp_df, "eval_group", metric)
        eff_r = compute_paired_effect_sizes(diffs_r, comp_r["mean_b"])
        boot_r = block_bootstrap_paired_diff(
            m01_grp, rand_grp_df, "eval_group", "eval_group", metric, n_resamples=10000, seed=42
        )
        paired_rows.append(
            {
                "comparison": "M01_vs_B01_exact_expectation",
                "unit": "geographical_group",
                "metric": metric,
                **comp_r,
            }
        )
        effect_rows.append(
            {
                "comparison": "M01_vs_B01_exact_expectation",
                "unit": "geographical_group",
                "metric": metric,
                **eff_r,
            }
        )
        boot_rows.append(
            {
                "comparison": "M01_vs_B01_exact_expectation",
                "unit": "group_block_bootstrap",
                "metric": metric,
                **boot_r,
            }
        )
        test_rows.extend(
            run_exploratory_paired_tests(
                diffs_r, f"M01_vs_B01_exact_expectation__{metric}", "geographical_group"
            )
        )

    # Multiple-comparison adjustment (Holm-Bonferroni across exploratory tests)
    test_df = pd.DataFrame(test_rows)
    test_df["holm_adjusted_p_value"] = holm_bonferroni_adjust(test_df["raw_p_value"].tolist())
    adj_df = test_df[
        [
            "comparison_id",
            "test_name",
            "raw_p_value",
            "holm_adjusted_p_value",
            "status",
            "qualification",
        ]
    ].copy()

    # 5. Ablations, M01-M02 sensitivity, E06/E07/E08, negative cities, rules, performance
    abl_rows = analyze_matched_ablations_statistically(
        city_df[city_df["config_id"] == "primary_30m_p35_len2_k2"]
    )
    mw_df = pd.read_csv(paths.results_metrics / "d07_mean_worst_agreement.csv")
    mw_summary = analyze_mean_worst_sensitivity(mw_df)

    m01_worst_val = float(m01_city["worst_coverage"].mean())
    b02_worst_val = float(
        prim_city[prim_city["method_id"] == "B02_support_ranking"]["worst_coverage"].mean()
    )
    b04_worst_val = float(
        prim_city[prim_city["method_id"] == "B04_single_scenario_exact"]["worst_coverage"].mean()
    )
    b05_worst_val = float(
        prim_city[prim_city["method_id"] == "B05_unweighted_multiscenario_exact"][
            "worst_coverage"
        ].mean()
    )
    m01_red_val = float(m01_city["mean_pairwise_redundancy"].mean())
    b02_red_val = float(
        prim_city[prim_city["method_id"] == "B02_support_ranking"][
            "mean_pairwise_redundancy"
        ].mean()
    )

    e06_df = summarize_sensitivity_by_config(
        pd.read_csv(paths.results_metrics / "d07_e06_travel_time_sensitivity.csv"),
        m01_worst_val,
        has_procedure=True,
    )
    e07_df = summarize_sensitivity_by_config(
        pd.read_csv(paths.results_metrics / "d07_e07_percentile_sensitivity.csv"),
        m01_worst_val,
    )
    e08_df = summarize_sensitivity_by_config(
        pd.read_csv(paths.results_metrics / "d07_e08_pattern_configuration.csv"),
        m01_worst_val,
    )
    neg_cities = investigate_negative_cities(prim_city, "B02_support_ranking")
    rules_df = pd.read_csv(paths.results_metrics / "d07_association_rules.csv")
    assoc_summary = (
        rules_df.sort_values(["scenario_id", "confidence", "lift"], ascending=[True, False, False])
        .groupby("scenario_id", as_index=False)
        .head(5)
    )
    perf_summary = summarize_e02_performance(
        pd.read_csv(paths.results_metrics / "d07_e02_mining_performance.csv")
    )

    # 6. RQ1-RQ6 assessments & scientific claim registry
    n_disagree_cfgs = int((mw_summary["n_differing_selections"] > 0).sum())
    rq_rows = build_rq_assessments(
        m01_worst_val,
        b02_worst_val,
        b04_worst_val,
        b05_worst_val,
        m01_red_val,
        b02_red_val,
        n_disagree_cfgs,
    )
    claims = build_scientific_claim_registry(
        m01_worst_val, b02_worst_val, b04_worst_val, b05_worst_val, m01_red_val, b02_red_val
    )

    # 7. Save all required artifacts
    stats_dir = paths.root / "results" / "statistics"
    stats_dir.mkdir(parents=True, exist_ok=True)
    paths.results_audits.mkdir(parents=True, exist_ok=True)
    paths.data_manifests.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(recon_rows).to_csv(
        paths.results_audits / "d08_inventory_reconciliation.csv", index=False
    )
    (paths.results_audits / "d08_analysis_validation.json").write_text(
        json.dumps(analysis_val, indent=2), encoding="utf-8"
    )
    pd.DataFrame(build_statistical_assumptions_table()).to_csv(
        paths.results_audits / "d08_statistical_assumptions.csv", index=False
    )

    prim_summary.to_csv(stats_dir / "d08_primary_summary.csv", index=False)
    city_desc.to_csv(stats_dir / "d08_city_descriptive.csv", index=False)
    group_desc.to_csv(stats_dir / "d08_group_descriptive.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(stats_dir / "d08_paired_comparisons.csv", index=False)
    pd.DataFrame(effect_rows).to_csv(stats_dir / "d08_effect_sizes.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(stats_dir / "d08_uncertainty_intervals.csv", index=False)
    test_df.to_csv(stats_dir / "d08_hypothesis_tests.csv", index=False)
    adj_df.to_csv(stats_dir / "d08_adjusted_pvalues.csv", index=False)
    pd.DataFrame(abl_rows).to_csv(stats_dir / "d08_ablation_analysis.csv", index=False)
    mw_summary.to_csv(stats_dir / "d08_mean_worst_analysis.csv", index=False)
    e06_df.to_csv(stats_dir / "d08_travel_time_analysis.csv", index=False)
    e07_df.to_csv(stats_dir / "d08_percentile_analysis.csv", index=False)
    e08_df.to_csv(stats_dir / "d08_pattern_budget_analysis.csv", index=False)
    pd.DataFrame(neg_cities).to_csv(stats_dir / "d08_failure_case_analysis.csv", index=False)
    assoc_summary.to_csv(stats_dir / "d08_association_analysis.csv", index=False)
    pd.DataFrame(perf_summary).to_csv(stats_dir / "d08_performance_analysis.csv", index=False)
    pd.DataFrame(rq_rows).to_csv(stats_dir / "d08_research_question_assessment.csv", index=False)
    (stats_dir / "d08_scientific_claim_registry.json").write_text(
        json.dumps(claims, indent=2), encoding="utf-8"
    )

    # Verify frozen inputs unchanged
    post_hashes = {
        "access_zip": sha256_file(paths.data_raw / "access.zip"),
        "access_metrics_csv": sha256_file(paths.data_raw / "access_metrics.csv"),
        "d07_inventory_csv": sha256_file(inv_path),
        "d07_city_parquet": sha256_file(city_pq),
        "d07_train_parquet": sha256_file(train_pq),
        "d07_summary_json": sha256_file(d07_sum_path),
    }
    if pre_hashes != post_hashes:
        raise RuntimeError("Frozen D00-D07 inputs changed during D08 analysis!")

    (paths.data_manifests / "d08_input_manifest.json").write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "git_revision": _get_git_revision(paths.root),
                "input_hashes": pre_hashes,
                "hashes_verified_unchanged": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    out_files = sorted(stats_dir.glob("d08_*")) + [
        paths.results_audits / "d08_inventory_reconciliation.csv",
        paths.results_audits / "d08_analysis_validation.json",
        paths.results_audits / "d08_statistical_assumptions.csv",
    ]
    (paths.data_manifests / "d08_output_manifest.json").write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "git_revision": _get_git_revision(paths.root),
                "outputs": {
                    str(p.relative_to(paths.root)): {
                        "size_bytes": p.stat().st_size,
                        "sha256": sha256_file(p),
                    }
                    for p in out_files
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - t_start
    summary = {
        "execution_seconds": round(elapsed, 3),
        "analysis_validation_passed": analysis_val["valid"],
        "negative_cities_count": len(neg_cities),
        "disagreeing_sensitivity_configs": n_disagree_cfgs,
        "approved_claims_count": sum(1 for c in claims if c["approved"]),
        "prohibited_claims_count": sum(1 for c in claims if not c["approved"]),
        "frozen_inputs_unchanged": True,
    }
    (paths.results_audits / "d08_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info("Completed D08 statistical analysis in %.2fs", elapsed)
    return summary


if __name__ == "__main__":
    run_d08_analysis()
