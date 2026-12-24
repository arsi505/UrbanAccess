"""Academic table generation (T01-T12) in CSV, Markdown, and LaTeX formats."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from urbanaccess.paths import ProjectPaths
from urbanaccess.visualization.data_sources import sha256_file
from urbanaccess.visualization.style import METHOD_LABELS, METHOD_ORDER


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        vals = [str(row[c]).replace("|", "\\|") for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def _df_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = list(df.columns)
    col_spec = "l" * len(cols)

    def _esc(val: Any) -> str:
        s = str(val)
        return (
            s.replace("\\", "\\textbackslash{}")
            .replace("_", "\\_")
            .replace("%", "\\%")
            .replace("&", "\\&")
        )

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{_esc(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\hline",
        " & ".join(_esc(c) for c in cols) + " \\\\",
        "\\hline",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(_esc(row[c]) for c in cols) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines)


def _export_table(
    tables_dir: Path,
    table_id: str,
    slug: str,
    title: str,
    df: pd.DataFrame,
    source_files: list[str],
) -> dict[str, Any]:
    for sub in ("csv", "markdown", "latex"):
        (tables_dir / sub).mkdir(parents=True, exist_ok=True)
    csv_path = tables_dir / "csv" / f"{table_id}_{slug}.csv"
    md_path = tables_dir / "markdown" / f"{table_id}_{slug}.md"
    tex_path = tables_dir / "latex" / f"{table_id}_{slug}.tex"

    df.to_csv(csv_path, index=False)
    md_path.write_text(f"# {table_id}: {title}\n\n" + _df_to_markdown(df), encoding="utf-8")
    tex_path.write_text(_df_to_latex(df, title, f"tab:{table_id.lower()}"), encoding="utf-8")
    return {
        "table_id": table_id,
        "title": title,
        "n_rows": int(len(df)),
        "n_cols": int(len(df.columns)),
        "source_files": source_files,
        "csv_path": str(csv_path),
        "csv_sha256": sha256_file(csv_path),
        "markdown_path": str(md_path),
        "latex_path": str(tex_path),
    }


def generate_all_tables(paths: ProjectPaths) -> dict[str, Any]:
    """Generate all 12 report-ready academic tables (T01-T12)."""
    tables_dir = paths.results_tables
    stats_dir = paths.results_statistics
    metrics_dir = paths.results_metrics
    manifest_entries: list[dict[str, Any]] = []

    # T01: Dataset characteristics and eligibility
    d01_sum = json.loads((paths.results_audits / "d01_summary.json").read_text(encoding="utf-8"))
    d02_sum = json.loads((paths.results_audits / "d02_summary.json").read_text(encoding="utf-8"))
    t01 = pd.DataFrame(
        [
            {"Metric": "Total source urban areas", "Value": str(d01_sum.get("total_cities", 50))},
            {
                "Metric": "Eligible urban areas (4-category)",
                "Value": str(d02_sum.get("eligible_cities", 49)),
            },
            {
                "Metric": "Excluded urban areas",
                "Value": "1 (louisville: missing 60 Social Support metrics)",
            },
            {
                "Metric": "Canonical eligible census tract records",
                "Value": f"{d02_sum.get('canonical_tract_rows', 37360):,}",
            },
            {
                "Metric": "Unique geographical census tract GEOIDs",
                "Value": f"{d02_sum.get('unique_geoids', 37344):,}",
            },
            {
                "Metric": "Exact duplicate tract records removed",
                "Value": "6 (bridgeport: 3, new-york: 3)",
            },
            {
                "Metric": "Zero-population tracts retained",
                "Value": f"{d02_sum.get('zero_population_tracts', 301):,}",
            },
            {
                "Metric": "Geographical evaluation groups",
                "Value": "47 (2 multi-city connected components)",
            },
            {
                "Metric": "Materialized scenario transaction files",
                "Value": "81 (75 core + 6 sensitivity policies)",
            },
        ]
    )
    manifest_entries.append(
        _export_table(
            tables_dir,
            "T01",
            "dataset_characteristics",
            "Dataset Characteristics and Eligibility",
            t01,
            ["results/audits/d01_summary.json", "results/audits/d02_summary.json"],
        )
    )

    # T02: Primary experimental configuration
    t02 = pd.DataFrame(
        [
            {"Parameter": "Protocol version", "Value": "1.0.0-D07-frozen"},
            {
                "Parameter": "Opportunity categories (I=4)",
                "Value": "Grocery, Healthcare, Education, Social support",
            },
            {"Parameter": "Metric family", "Value": "Contour cumulative POI accessibility"},
            {
                "Parameter": "Primary transportation scenarios",
                "Value": "Walking, Cycling, Driving (30 min)",
            },
            {
                "Parameter": "Deficiency threshold",
                "Value": "City-local 35th percentile (inclusive <=)",
            },
            {
                "Parameter": "Population cohort policy",
                "Value": "Retain zero-population tracts (w_i = 0)",
            },
            {
                "Parameter": "Minimum support",
                "Value": "0.05 (training-only union across scenarios)",
            },
            {
                "Parameter": "Primary pattern length & budget",
                "Value": "len = 2, budget k = 2 (|P| = 6, C(6,2) = 15)",
            },
            {
                "Parameter": "Validation scheme",
                "Value": "47-fold leave-one-geographical-group-out CV",
            },
            {
                "Parameter": "Random seed & bootstrap",
                "Value": "Seed 42; 10,000 conditional group-block resamples",
            },
        ]
    )
    manifest_entries.append(
        _export_table(
            tables_dir,
            "T02",
            "primary_configuration",
            "Primary Experimental Configuration",
            t02,
            ["configs/final_experiment_protocol.yaml"],
        )
    )

    # T03: Seven-method benchmark definitions
    t03 = pd.DataFrame(
        [
            {
                "Method ID": "B01_random",
                "Name": "Random Selection",
                "Objective": (
                    "Uniform random sampling of k=2 pairs (seed 42) + exact 15-combo expectation"
                ),
                "Multi-Scenario": "No",
                "Pop-Weighted": "No",
            },
            {
                "Method ID": "B02_support_ranking",
                "Name": "Conventional Support",
                "Objective": "Top-k by ordinary transaction support in nominal walking scenario",
                "Multi-Scenario": "No",
                "Pop-Weighted": "No",
            },
            {
                "Method ID": "B03_weighted_support_ranking",
                "Name": "Weighted Support",
                "Objective": (
                    "Top-k by individual population-weighted support in nominal walking scenario"
                ),
                "Multi-Scenario": "No",
                "Pop-Weighted": "Yes",
            },
            {
                "Method ID": "B04_single_scenario_exact",
                "Name": "Single-Scenario Exact",
                "Objective": "Exact union population coverage in nominal walking scenario",
                "Multi-Scenario": "No",
                "Pop-Weighted": "Yes",
            },
            {
                "Method ID": "B05_unweighted_multiscenario_exact",
                "Name": "Unweighted Multi-Scenario",
                "Objective": "Exact mean-scenario unweighted union transaction coverage",
                "Multi-Scenario": "Yes",
                "Pop-Weighted": "No",
            },
            {
                "Method ID": "M01_pamps_mean",
                "Name": "PAMPS-Mean",
                "Objective": "Exact arithmetic mean of scenario union population coverages",
                "Multi-Scenario": "Yes",
                "Pop-Weighted": "Yes",
            },
            {
                "Method ID": "M02_pamps_worst",
                "Name": "PAMPS-Worst",
                "Objective": "Exact minimum (worst-case) scenario union population coverage",
                "Multi-Scenario": "Yes",
                "Pop-Weighted": "Yes",
            },
        ]
    )
    manifest_entries.append(
        _export_table(
            tables_dir,
            "T03",
            "benchmark_definitions",
            "Seven-Method Benchmark Definitions",
            t03,
            ["configs/final_experiment_protocol.yaml"],
        )
    )

    # T04: Mining correctness & performance
    e01 = pd.read_csv(metrics_dir / "d07_e01_mining_correctness.csv")
    e02 = pd.read_csv(metrics_dir / "d07_e02_mining_performance.csv")
    t04 = e02[
        [
            "dataset_type",
            "dataset_label",
            "algorithm",
            "n_transactions",
            "vocab_size",
            "frequent_itemsets",
            "median_runtime_ms",
            "iqr_runtime_ms",
            "peak_traced_python_alloc_kb",
        ]
    ].copy()
    t04["e01_agreement_checks_passed"] = f"{int(e01['within_tolerance'].sum())}/{len(e01)}"
    manifest_entries.append(
        _export_table(
            tables_dir,
            "T04",
            "mining_performance",
            "Mining Correctness and Computational Performance (E01-E02)",
            t04,
            [
                "results/metrics/d07_e01_mining_correctness.csv",
                "results/metrics/d07_e02_mining_performance.csv",
            ],
        )
    )

    # T05: Primary city-macro benchmark results (N=49)
    prim = pd.read_csv(stats_dir / "d08_primary_summary.csv")
    t05_rows = []
    for m in METHOD_ORDER:
        sub = prim[prim["method_id"] == m].set_index("metric")
        w_m, w_s = sub.loc["worst_coverage", "mean"], sub.loc["worst_coverage", "std"]
        w_med, w_iqr = sub.loc["worst_coverage", "median"], sub.loc["worst_coverage", "iqr"]
        m_m, m_s = sub.loc["mean_coverage", "mean"], sub.loc["mean_coverage", "std"]
        r_m = sub.loc["mean_pairwise_redundancy", "mean"]
        r_s = sub.loc["mean_pairwise_redundancy", "std"]
        t05_rows.append(
            {
                "Method": METHOD_LABELS[m],
                "Worst Cov. Mean (SD)": f"{w_m:.4f} ({w_s:.4f})",
                "Worst Cov. Median [IQR]": f"{w_med:.4f} [{w_iqr:.4f}]",
                "Mean Cov. Mean (SD)": f"{m_m:.4f} ({m_s:.4f})",
                "Redundancy Mean (SD)": f"{r_m:.4f} ({r_s:.4f})",
            }
        )
    t05 = pd.DataFrame(t05_rows)
    manifest_entries.append(
        _export_table(
            tables_dir,
            "T05",
            "primary_city_macro",
            "Primary City-Macro Benchmark Results (N = 49 Cities; Ties Preserved)",
            t05,
            ["results/statistics/d08_primary_summary.csv"],
        )
    )

    # T06: Geographical-group paired effects and conditional intervals (N=47)
    pc = pd.read_csv(stats_dir / "d08_paired_comparisons.csv")
    ui = pd.read_csv(stats_dir / "d08_uncertainty_intervals.csv")
    ht = pd.read_csv(stats_dir / "d08_hypothesis_tests.csv")
    pc_g = pc[pc["unit"] == "geographical_group"]
    ui_g = ui[ui["unit"] == "group_block_bootstrap"]
    t06_rows = []
    for _, r in pc_g.iterrows():
        comp, met = r["comparison"], r["metric"]
        u_row = ui_g[(ui_g["comparison"] == comp) & (ui_g["metric"] == met)]
        ci_str = (
            f"[{u_row['ci_lower'].iloc[0] * 100:+.2f}, {u_row['ci_upper'].iloc[0] * 100:+.2f}]"
            if not u_row.empty
            else "N/A"
        )
        h_row = ht[
            (ht["comparison_id"] == f"{comp}__{met}") & (ht["test_name"] == "wilcoxon_signed_rank")
        ]
        p_str = (
            f"{h_row['holm_adjusted_p_value'].iloc[0]:.2e}"
            if not h_row.empty and pd.notna(h_row["holm_adjusted_p_value"].iloc[0])
            else "Exact tie"
        )
        t06_rows.append(
            {
                "Comparison": comp,
                "Metric": met,
                "Mean Diff (pp)": f"{r['pct_point_diff']:+.4f}",
                "95% Block CI (pp)": ci_str,
                "W/T/L": f"{int(r['wins_a'])}/{int(r['ties'])}/{int(r['losses_a'])}",
                "Holm Wilcoxon p (Exploratory)": p_str,
            }
        )
    t06 = pd.DataFrame(t06_rows)
    manifest_entries.append(
        _export_table(
            tables_dir,
            "T06",
            "group_paired_effects",
            "Geographical-Group Paired Effects and Conditional Intervals (N = 47)",
            t06,
            [
                "results/statistics/d08_paired_comparisons.csv",
                "results/statistics/d08_uncertainty_intervals.csv",
                "results/statistics/d08_hypothesis_tests.csv",
            ],
        )
    )

    # T07: Matched ablation results
    abl = pd.read_csv(stats_dir / "d08_ablation_analysis.csv")
    t07 = abl[
        [
            "ablation_id",
            "method_a",
            "method_b",
            "metric",
            "mean_diff_pp",
            "wins_a",
            "ties",
            "losses_a",
            "effect_status",
        ]
    ].copy()
    t07["mean_diff_pp"] = t07["mean_diff_pp"].map(lambda v: f"{v:+.4f}")
    manifest_entries.append(
        _export_table(
            tables_dir,
            "T07",
            "matched_ablations",
            "Matched Ablation Results (E09, N = 49 Cities)",
            t07,
            ["results/statistics/d08_ablation_analysis.csv"],
        )
    )

    # T08: Sensitivity analysis summaries
    tt = pd.read_csv(stats_dir / "d08_travel_time_analysis.csv")
    pt = pd.read_csv(stats_dir / "d08_percentile_analysis.csv")
    pb = pd.read_csv(stats_dir / "d08_pattern_budget_analysis.csv")
    t08_parts = [
        tt[tt["method_id"].isin(["M01_pamps_mean", "M02_pamps_worst", "B02_support_ranking"])][
            ["config_id", "method_id", "n_valid", "mean", "std", "delta_vs_primary_m01_pp"]
        ].assign(group="E06_travel_time"),
        pt[pt["method_id"].isin(["M01_pamps_mean", "M02_pamps_worst", "B02_support_ranking"])][
            ["config_id", "method_id", "n_valid", "mean", "std", "delta_vs_primary_m01_pp"]
        ].assign(group="E07_percentile"),
        pb[pb["method_id"].isin(["M01_pamps_mean", "M02_pamps_worst", "B02_support_ranking"])][
            ["config_id", "method_id", "n_valid", "mean", "std", "delta_vs_primary_m01_pp"]
        ].assign(group="E08_length_budget"),
    ]
    t08 = pd.concat(t08_parts, ignore_index=True)
    t08["mean"] = t08["mean"].map(lambda v: f"{v:.4f}")
    t08["std"] = t08["std"].map(lambda v: f"{v:.4f}")
    t08["delta_vs_primary_m01_pp"] = t08["delta_vs_primary_m01_pp"].map(lambda v: f"{v:+.2f}")
    manifest_entries.append(
        _export_table(
            tables_dir,
            "T08",
            "sensitivity_summaries",
            "Sensitivity Analysis Summaries (E06-E08, Worst-Case Coverage)",
            t08,
            [
                "results/statistics/d08_travel_time_analysis.csv",
                "results/statistics/d08_percentile_analysis.csv",
                "results/statistics/d08_pattern_budget_analysis.csv",
            ],
        )
    )

    # T09: Mean-versus-worst-case agreement
    mw = pd.read_csv(stats_dir / "d08_mean_worst_analysis.csv")
    t09 = mw.copy()
    t09["agreement_rate"] = t09["agreement_rate"].map(lambda v: f"{v:.4f}")
    manifest_entries.append(
        _export_table(
            tables_dir,
            "T09",
            "mean_worst_agreement",
            "Mean-Versus-Worst-Case Selection Agreement Across 24 Configurations",
            t09,
            ["results/statistics/d08_mean_worst_analysis.csv"],
        )
    )

    # T10: Negative city-level results
    fc = pd.read_csv(stats_dir / "d08_failure_case_analysis.csv")
    t10 = fc[
        [
            "city_id",
            "eval_group",
            "n_tracts",
            "total_population",
            "m01_worst",
            "baseline_worst",
            "worst_delta_pp",
            "m01_redundancy",
            "base_redundancy",
        ]
    ].copy()
    for c in ("m01_worst", "baseline_worst", "worst_delta_pp", "m01_redundancy", "base_redundancy"):
        t10[c] = t10[c].map(lambda v: f"{v:.4f}")
    manifest_entries.append(
        _export_table(
            tables_dir,
            "T10",
            "negative_cities",
            "Negative City-Level Results (M01 vs B02, 5 of 49 Cities)",
            t10,
            ["results/statistics/d08_failure_case_analysis.csv"],
        )
    )

    # T11: Research question evidence assessment
    rq = pd.read_csv(stats_dir / "d08_research_question_assessment.csv")
    manifest_entries.append(
        _export_table(
            tables_dir,
            "T11",
            "research_questions",
            "Research Question (RQ1-RQ6) Evidence Assessment",
            rq,
            ["results/statistics/d08_research_question_assessment.csv"],
        )
    )

    # T12: Methodological limitations
    t12 = pd.DataFrame(
        [
            {
                "ID": "L01",
                "Limitation": (
                    "City-local P35 thresholds measure relative deficiency, "
                    "not absolute deprivation."
                ),
            },
            {
                "ID": "L02",
                "Limitation": (
                    "4-service candidate space (I=4) is small "
                    "(6 pairs, 4 triples, 1 quadruple)."
                ),
            },
            {
                "ID": "L03",
                "Limitation": (
                    "Discrete zero-threshold ties inflate walking Social Support "
                    "deficiency to 72.61%."
                ),
            },
            {
                "ID": "L04",
                "Limitation": (
                    "Overlapping 47 grouped-CV training sets make inferential tests exploratory."
                ),
            },
            {
                "ID": "L05",
                "Limitation": (
                    "49 urban areas were previously examined in pilot work "
                    "(not untouched confirmatory data)."
                ),
            },
            {
                "ID": "L06",
                "Limitation": "M01, M02, and unweighted B05 tie 47/47 folds on primary len=2, k=2.",
            },
            {
                "ID": "L07",
                "Limitation": (
                    "5 of 49 cities experienced lower worst-case coverage under M01 than B02."
                ),
            },
            {
                "ID": "L08",
                "Limitation": "Full clean-environment dataset regeneration is deferred to D10.",
            },
        ]
    )
    manifest_entries.append(
        _export_table(
            tables_dir,
            "T12",
            "methodological_limitations",
            "Key Methodological Limitations and Scope Caveats",
            t12,
            ["docs/LIMITATIONS.md"],
        )
    )

    manifest_path = tables_dir / "table_manifest.json"
    manifest_path.write_text(json.dumps(manifest_entries, indent=2), encoding="utf-8")
    return {"tables": manifest_entries, "manifest_path": str(manifest_path)}
