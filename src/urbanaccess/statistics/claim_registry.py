"""Research question (RQ1-RQ6) assessments and machine-readable scientific claim registry."""

from typing import Any


def build_rq_assessments(
    m01_worst: float,
    b02_worst: float,
    b04_worst: float,
    b05_worst: float,
    m01_red: float,
    b02_red: float,
    n_disagree_configs: int,
) -> list[dict[str, Any]]:
    """Build structured evidence-based assessment for RQ1-RQ6."""
    return [
        {
            "rq_id": "RQ1",
            "question": (
                "What combinations of relative accessibility deficiencies frequently occur "
                "across urban neighborhoods?"
            ),
            "experiments": "E01, E03, D07 descriptive mining",
            "numerical_evidence": (
                "All 15 nonempty subsets of {Grocery, Healthcare, Education, Social support} "
                "meet min_support=0.05 in walking/cycling/driving 30m P35; Healthcare+Social "
                "support and Education+Social support have the highest individual walking support."
            ),
            "status": "Descriptive finding only",
            "limitations": (
                "Relative P35 deficiency (not absolute deprivation); small 4-service space."
            ),
        },
        {
            "rq_id": "RQ2",
            "question": (
                "Does population-aware pattern selection improve unique population coverage "
                "compared with conventional support ranking?"
            ),
            "experiments": "E03, E09 (Ablations A, B, C, D, E)",
            "numerical_evidence": (
                f"M01 ({m01_worst:.6f}) outperforms B02 ({b02_worst:.6f}) by "
                f"+{(m01_worst - b02_worst) * 100:.2f} pp (44/49 cities) and lowers redundancy "
                f"({m01_red:.6f} vs {b02_red:.6f}), BUT Ablation D (M01 vs unweighted "
                f"B05={b05_worst:.6f}) shows 0.00 pp difference on len=2, k=2."
            ),
            "status": "Partially supported",
            "limitations": (
                "Improvement over B02 is driven by collective multi-scenario union optimization "
                "(Ablation C/F), not population weighting alone on len=2, k=2."
            ),
        },
        {
            "rq_id": "RQ3",
            "question": (
                "Does multi-scenario optimization produce more representative patterns than "
                "single-scenario optimization?"
            ),
            "experiments": "E03, E09 (Ablation F)",
            "numerical_evidence": (
                f"M01 ({m01_worst:.6f}) improves worst-case coverage over walking-only B04 "
                f"({b04_worst:.6f}) by +{(m01_worst - b04_worst) * 100:.2f} pp (44 wins, "
                "5 losses) and reduces redundancy by -9.76 pp."
            ),
            "status": "Supported within the evaluated configurations",
            "limitations": "5 of 49 cities declined; overlapping CV training sets.",
        },
        {
            "rq_id": "RQ4",
            "question": "How effectively do selected patterns generalize across urban areas?",
            "experiments": "E04 (47 grouped-CV folds)",
            "numerical_evidence": (
                "Both M01/M02 and B02/B04 select identical patterns on 47/47 folds; M01 wins "
                "44/49 cities on worst-case coverage (mean +4.63 pp) using local city-relative "
                "P35 thresholds."
            ),
            "status": "Partially supported",
            "limitations": (
                "Exploratory CV on previously examined cities; descriptive local normalization."
            ),
        },
        {
            "rq_id": "RQ5",
            "question": (
                "How sensitive are discovered patterns to accessibility thresholds, "
                "transportation modes and pattern selection budgets?"
            ),
            "experiments": "E05, E06, E07, E08",
            "numerical_evidence": (
                "Coverage varies strongly with percentile (P20: 0.217 to P40: 0.439), strict "
                "vs inclusive (0.165 vs 0.383), travel time (15m: 0.395 to 90m: 0.372), and "
                "length/budget (len4_k2 infeasible)."
            ),
            "status": "Supported within the evaluated configurations",
            "limitations": "Zero-threshold ties inflate walking inclusive rates.",
        },
        {
            "rq_id": "RQ6",
            "question": (
                "Under what conditions does worst-case optimization outperform, match or "
                "underperform mean-scenario optimization?"
            ),
            "experiments": "E03, E05-E09, mean-worst agreement",
            "numerical_evidence": (
                f"M01 and M02 match 100% on primary len=2, k=2 (47/47 folds) and all "
                f"E05/E06/E07-inclusive configs, but diverge in {n_disagree_configs} "
                "sensitivity configs (len2_k3, len3_k1-k3, len2_k1, strict_lt)."
            ),
            "status": "Partially supported",
            "limitations": (
                "On primary len=2, k=2, M02 never outperforms M01; divergences appear only at "
                "k=3 or len=3."
            ),
        },
    ]


def build_scientific_claim_registry(
    m01_worst: float,
    b02_worst: float,
    b04_worst: float,
    b05_worst: float,
    m01_red: float,
    b02_red: float,
) -> list[dict[str, Any]]:
    """Build machine-readable claim registry separating approved vs prohibited claims."""
    return [
        {
            "claim_id": "C01_approved",
            "proposed_wording": (
                f"Under the 47-fold grouped-CV primary configuration (len=2, k=2), PAMPS-Mean "
                f"and PAMPS-Worst achieved {m01_worst:.4f} macro-average city worst-case coverage "
                f"compared with {b02_worst:.4f} for conventional support ranking "
                f"(+{(m01_worst - b02_worst) * 100:.2f} pp, 44/49 cities improved) and reduced "
                f"mean pairwise redundancy from {b02_red:.4f} to {m01_red:.4f}."
            ),
            "supporting_experiment": "E03, E04",
            "source_file": "results/statistics/d08_paired_comparisons.csv",
            "qualification": (
                "Exploratory grouped CV; descriptive local P35 thresholds; 5 cities declined."
            ),
            "approved": True,
        },
        {
            "claim_id": "C02_approved",
            "proposed_wording": (
                f"Matched ablations isolate collective multi-scenario union optimization "
                f"(+{(m01_worst - b04_worst) * 100:.2f} pp) as the driver of primary worst-case "
                f"gains, whereas population weighting alone (vs unweighted B05={b05_worst:.4f}) "
                "and mean-vs-worst optimization produced identical selections on all 47 primary "
                "folds."
            ),
            "supporting_experiment": "E09",
            "source_file": "results/statistics/d08_ablation_analysis.csv",
            "qualification": "Specific to the 4-service, len=2, k=2 primary space.",
            "approved": True,
        },
        {
            "claim_id": "C03_prohibited",
            "proposed_wording": (
                "PAMPS outperforms every baseline across all cities and configurations."
            ),
            "reason_rejected": (
                "M01/M02 tied B05 on all 47 primary folds and underperformed B02/B04 in 5 of "
                "49 cities."
            ),
            "approved": False,
        },
        {
            "claim_id": "C04_prohibited",
            "proposed_wording": "Population weighting independently improves primary coverage.",
            "reason_rejected": (
                "Ablations A, D, and E show 0.00 pp difference on primary len=2, k=2."
            ),
            "approved": False,
        },
        {
            "claim_id": "C05_prohibited",
            "proposed_wording": (
                "Worst-case optimization is universally superior to mean-scenario optimization."
            ),
            "reason_rejected": (
                "M01 and M02 selected identical pairs on 47/47 primary folds and 940/1,128 "
                "sensitivity pairs."
            ),
            "approved": False,
        },
        {
            "claim_id": "C06_prohibited",
            "proposed_wording": (
                "PAMPS invents a novel optimization algorithm or association rules establish "
                "causality."
            ),
            "reason_rejected": (
                "PAMPS integrates established techniques; association rules are non-causal "
                "co-occurrences."
            ),
            "approved": False,
        },
    ]
