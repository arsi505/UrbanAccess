"""Complete figure caption registry for UrbanAccess D09 (F01-F17)."""

from __future__ import annotations

from pathlib import Path

FIGURE_CAPTIONS: dict[str, dict[str, str]] = {
    "F01": {
        "title": "UrbanAccess / PAMPS End-to-End Methodology Architecture",
        "config": "Protocol 1.0.0-D07-frozen",
        "claims": "C01_approved, C02_approved",
        "caption": (
            "End-to-end methodology diagram for UrbanAccess and PAMPS across 50 audited US urban "
            "areas (49 eligible, 37,360 census tracts, 47 geographical groups). Stage 1 constructs "
            "city-local percentile deficiency transactions; Stage 2 restricts frequent itemset "
            "mining (Apriori/FP-Growth, min_support=0.05) and exact k-pattern selection strictly "
            "to training partitions; Stage 3 evaluates frozen selections S* on withheld groups; "
            "Stage 4 performs paired statistics, conditional group-block bootstrap, and ablations."
        ),
    },
    "F02": {
        "title": "Geographical Distribution of the 50 Audited Urban Areas",
        "config": "D01/D02 Eligibility & Geographical Groups",
        "claims": "Descriptive context",
        "caption": (
            "Spatial distribution (Panel A, tract-centroid coordinates) and tract counts (Panel B) "
            "across all 50 audited US urban areas. Forty-nine cities are eligible for 4-category "
            "analysis (including 5 historical development cities and 2 geographically overlapping "
            "city pairs linked by dashed lines: Bridgeport-New York and Phoenix-Tucson), while "
            "Louisville (281 tracts) is excluded due to 60 missing Social Support indicators."
        ),
    },
    "F03": {
        "title": "City-Level Realized Relative Deficiency Proportions (30 min, P35)",
        "config": "walking_30m_p35, cycling_30m_p35, driving_30m_p35",
        "claims": "Descriptive context (RQ1, RQ5)",
        "caption": (
            "Boxplots of city-level realized relative deficiency proportions (%) across 49 "
            "eligible cities for Grocery, Healthcare, Education, and Social Support under "
            "walking, cycling, and driving scenarios at the 35th percentile (inclusive <=). "
            "Inclusive boundary ties at zero accessibility cause walking Social Support deficiency "
            "to average 72.61% above the nominal 35% reference (dashed line). Values reflect "
            "city-relative deficiency rather than absolute deprivation."
        ),
    },
    "F04": {
        "title": "Descriptive All-City Two-Item Support Heatmap",
        "config": "All-city 37,360 tracts (30 min, P35)",
        "claims": "Descriptive context (RQ1)",
        "caption": (
            "Ordinary transaction support (Panel A) and population-weighted support (Panel B) "
            "for all 6 two-item combinations across walking, cycling, and driving 30-minute P35 "
            "scenarios (N=37,360 tracts). All 6 pairs exceed min_support=0.05. Asterisks mark the "
            "pair selected by primary PAMPS (Grocery+Education and Healthcare+Social support). "
            "Descriptive all-city mining is shown separately from held-out CV evaluation."
        ),
    },
    "F05": {
        "title": "Mining Algorithm Computational Performance (E01-E02)",
        "config": "D07 E02 (Real V=4 and Synthetic V=6..12)",
        "claims": "Descriptive context",
        "caption": (
            "Median runtime (ms, with min-max error bars) on real V=4 transactions (Panel A, "
            "N=37,360), log-scale runtime on synthetic datasets (Panel B), and peak traced Python "
            "allocations in KB via tracemalloc (Panel C, distinct from total process RSS) for "
            "Apriori, FP-Growth, and exhaustive enumeration. No asymptotic scalability claims are "
            "drawn from the small V=4 real-world vocabulary."
        ),
    },
    "F06": {
        "title": "Primary Seven-Method Benchmark Comparison",
        "config": "primary_30m_p35_len2_k2 (E03/E04)",
        "claims": "C01_approved",
        "caption": (
            "Zero-based comparison of all seven primary methods on worst-case population coverage "
            "under both City-Macro (Panel A, N=49 cities) and Geo-Group-Macro (Panel B, N=47 "
            "groups with B01 exact 15-combination expectation). B02, B03, and B04 tie at 0.3364 "
            "(city-macro), while unweighted B05, M01, and M02 tie at 0.3827 (city-macro)."
        ),
    },
    "F07": {
        "title": "Primary Coverage and Pairwise Redundancy Comparison",
        "config": "primary_30m_p35_len2_k2 (E03/E04)",
        "claims": "C01_approved",
        "caption": (
            "City-level mean and standard deviation (N=49 cities) across worst-case coverage "
            "(Panel A, higher preferable), mean-scenario coverage (Panel B, higher preferable), "
            "and population-weighted pairwise redundancy (Panel C, lower preferable). M01, M02, "
            "and B05 reduce redundancy from 0.6931 (B02-B04) to 0.5955 (-9.76 pp)."
        ),
    },
    "F08": {
        "title": "City-Level Paired Differences: PAMPS-Mean vs B02 Support",
        "config": "primary_30m_p35_len2_k2 (E04)",
        "claims": "C01_approved",
        "caption": (
            "Sorted paired worst-case population coverage differences (M01 minus B02, percentage "
            "points) across all 49 eligible cities. Forty-four cities show positive gains (mean "
            "+4.63 pp), while 5 cities exhibit negative outcomes: Bridgeport (-3.45 pp), Hartford "
            "(-2.25 pp), Providence (-2.02 pp), Jacksonville (-0.51 pp), and Buffalo (-0.0026 pp)."
        ),
    },
    "F09": {
        "title": "Geographical-Group Paired Effects and Conditional Bootstrap Intervals",
        "config": "primary_30m_p35_len2_k2 (N=47 groups)",
        "claims": "C01_approved, C02_approved",
        "caption": (
            "Forest plot of group-level paired differences (pp) with conditional 95% group-block "
            "percentile bootstrap intervals (10,000 resamples, seed=42, N=47 groups). M01 vs "
            "B02/B03/B04 yields +4.62 pp [+3.31, +6.09] on worst-case coverage; M01 vs B05 and "
            "M02 vs M01 are exact zero-difference ties. Intervals condition on realized 47-fold "
            "CV predictions and do not fully account for training-set overlap."
        ),
    },
    "F10": {
        "title": "Transportation-Mode Sensitivity (E05)",
        "config": "E05 mode subsets (30 min, P35, len=2, k=2)",
        "claims": "RQ5",
        "caption": (
            "City-macro worst-case coverage (N=49) across single-mode and two-mode scenario "
            "collections under training-time reselection (Panel A) and fixed-pattern transfer "
            "(Panel B) for B02 Support and M01 PAMPS-Mean (=M02 across all E05 subsets)."
        ),
    },
    "F11": {
        "title": "Travel-Time Threshold Sensitivity (E06)",
        "config": "E06 (15, 30, 45, 60, 90 min, P35, len=2, k=2)",
        "claims": "RQ5",
        "caption": (
            "City-macro worst-case population coverage (%) across 15- to 90-minute thresholds "
            "under pattern reselection (Panel A) and fixed 30m-pattern transfer (Panel B). "
            "M01 (=M02) consistently exceeds B02 and B04 across thresholds, though city-relative "
            "percentile normalization does not enforce monotonicity across travel times."
        ),
    },
    "F12": {
        "title": "Deficiency-Percentile and Boundary-Tie Sensitivity (E07)",
        "config": "E07 (P20-P40 inclusive <= and P35 strict <)",
        "claims": "RQ5",
        "caption": (
            "Realized deficiency proportion and zero-threshold frequency (Panel A) alongside "
            "worst-case coverage (Panel B, N=49) across P20-P40 inclusive and P35 strict (<). "
            "Strict < drops M01 coverage from 38.27% to 16.49% by excluding zero-accessibility "
            "ties; higher coverage at P40 reflects broader deficiency prevalence."
        ),
    },
    "F13": {
        "title": "Pattern Length and Selection Budget Grid (E08)",
        "config": "E08 (len in {2,3,4}, k in {1,2,3}, 30m, P35)",
        "claims": "RQ5, RQ6",
        "caption": (
            "Heatmap of M01 PAMPS-Mean worst-case coverage (%) and pairwise redundancy across "
            "pattern lengths 2-4 and budgets 1-3. Hatched cell marks E08_len4_k2 as "
            "scientifically infeasible across all 47 folds because |P|=1 candidate cannot "
            "satisfy budget k=2."
        ),
    },
    "F14": {
        "title": "Matched Ablation Decomposition (E09)",
        "config": "E09 Ablations A-G (N=49 cities)",
        "claims": "C02_approved",
        "caption": (
            "Paired percentage-point differences across matched ablations A-G for worst-case "
            "coverage (Panel A) and pairwise redundancy (Panel B). Population weighting in "
            "ranking/optimization (A, D, E), single-scenario union (B), and worst-vs-mean "
            "objective (G) yield exact 0.00 pp differences, isolating collective multi-scenario "
            "union optimization (C, F: +4.63 pp, -9.76 pp redundancy) as the primary driver."
        ),
    },
    "F15": {
        "title": "Mean-Scenario vs Worst-Case Selection Agreement (M01 vs M02)",
        "config": "All 24 sensitivity/primary configs x 47 folds (1,128 pairs)",
        "claims": "RQ6, C05_prohibited",
        "caption": (
            "Selection agreement (Panel A) and held-out coverage trade-off (Panel B, M02 minus "
            "M01 in pp) across sensitivity configurations. M01 and M02 selected identical "
            "patterns in 18/24 configurations (893/1,128 feasible pairs) and diverged in 6 "
            "configs (188 pairs), while E08_len4_k2 (47 folds) is shown separately as infeasible."
        ),
    },
    "F16": {
        "title": "Representative Pattern-Pair Selection Frequencies",
        "config": "primary_30m_p35_len2_k2 (47 training folds)",
        "claims": "C01_approved",
        "caption": (
            "Selection frequency of two-item pattern pairs across 47 grouped-CV training folds. "
            "B02, B03, and B04 selected Education+Social & Healthcare+Social on 47/47 folds; "
            "B05, M01, and M02 selected Grocery+Education & Healthcare+Social on 47/47 folds. "
            "Co-occurrence patterns are descriptive and non-causal."
        ),
    },
    "F17": {
        "title": "Training-Set Optimization Diagnostics: Coverage Trade-Offs and Pareto Frontier",
        "config": "D05 historical_dev (C(6,2)=15 combinations, 30m P35)",
        "claims": "C02_approved",
        "caption": (
            "Training-set optimization diagnostics plotting mean-scenario vs worst-case coverage "
            "for all 15 feasible length-2, budget-2 combinations on the historical development "
            "partition. Only 3 combinations are Pareto-nondominated, and a single combination "
            "(Grocery+Education ; Healthcare+Social support) uniquely maximizes both objectives. "
            "This reflects training-set optimization geometry, not held-out performance."
        ),
    },
}


def write_captions_markdown(figures_dir: Path) -> Path:
    """Write human-readable figure_captions.md under results/figures/."""
    lines = ["# UrbanAccess — Phase D09 Figure Captions Registry\n"]
    for fig_id, info in FIGURE_CAPTIONS.items():
        lines.append(f"## {fig_id}: {info['title']}")
        lines.append(f"- **Configuration:** {info['config']}")
        lines.append(f"- **Related Claims:** {info['claims']}")
        lines.append(f"- **Caption:** {info['caption']}\n")
    out_path = figures_dir / "figure_captions.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
