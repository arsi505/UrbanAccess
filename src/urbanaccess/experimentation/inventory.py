"""Deterministic master experiment inventory builder for Phase D07."""

from typing import Any

import pandas as pd


def build_experiment_inventory(
    proto: dict[str, Any],
    cv_folds: list[dict[str, Any]],
    input_hashes: dict[str, str],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Generate deterministic D07 experiment inventory and configuration manifest."""
    prim = proto["primary_configuration"]
    primary_methods = list(proto["methods"]["primary_benchmarks"]) + list(
        proto["methods"]["proposed_pamps"]
    )
    ablation_variants = list(proto["methods"]["matched_ablation_variants"])
    all_9_methods = primary_methods + ablation_variants
    modes = list(prim["transportation_modes"])
    prim_scens = [
        f"{m}_{prim['travel_time_minutes']}m_p{prim['deficiency_percentile']}" for m in modes
    ]

    configs_meta: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    def _add_cfg(
        group_id: str,
        cfg_id: str,
        methods: list[str],
        scens: list[str],
        t_min: int,
        pct: int,
        comp_pol: str,
        pop_pol: str,
        p_len: int,
        budget: int,
        fold_list: list[dict[str, Any]],
        feasible: bool = True,
    ) -> None:
        configs_meta.append(
            {
                "experiment_group": group_id,
                "config_id": cfg_id,
                "scenarios": scens,
                "travel_time_minutes": t_min,
                "percentile": pct,
                "comparison_policy": comp_pol,
                "population_policy": pop_pol,
                "min_support": prim["min_support"],
                "pattern_length": p_len,
                "budget": budget,
                "methods": methods,
                "n_folds": len(fold_list),
                "expected_feasible": feasible,
            }
        )
        for fold in fold_list:
            for m_id in methods:
                rows.append(
                    {
                        "run_id": f"{group_id}__{cfg_id}__{fold['fold_id']}__{m_id}",
                        "experiment_group": group_id,
                        "config_id": cfg_id,
                        "method_id": m_id,
                        "partition_id": fold["fold_id"],
                        "train_groups": "|".join(fold["train_groups"]),
                        "eval_groups": fold["eval_group"],
                        "scenarios": "|".join(scens),
                        "travel_time_minutes": t_min,
                        "percentile": pct,
                        "comparison_policy": comp_pol,
                        "population_policy": pop_pol,
                        "min_support": prim["min_support"],
                        "pattern_length": p_len,
                        "budget": budget,
                        "random_seed": prim["random_seed"] if "B01" in m_id else "",
                        "accessibility_content_sha256": input_hashes.get(
                            "accessibility_tracts_content_sha256", ""
                        ),
                        "expected_feasible": feasible,
                        "status": "pending",
                    }
                )

    # E01 & E02 (Mining correctness & performance)
    _add_cfg(
        "E01",
        "E01_mining_correctness",
        ["apriori", "fp_growth", "exhaustive"],
        prim_scens,
        30,
        35,
        "inclusive_le",
        "retain_zero_pop",
        4,
        0,
        [{"fold_id": "full_and_synthetic", "train_groups": ["all"], "eval_group": "none"}],
    )
    _add_cfg(
        "E02",
        "E02_mining_performance",
        ["apriori", "fp_growth", "exhaustive"],
        prim_scens,
        30,
        35,
        "inclusive_le",
        "retain_zero_pop",
        4,
        0,
        [{"fold_id": "real_49_cities_and_syn", "train_groups": ["all"], "eval_group": "none"}],
    )

    # E03 & E04 (Primary 47-fold benchmark & cross-city evaluation, + matched variants for E09)
    _add_cfg(
        "E03",
        "primary_30m_p35_len2_k2",
        all_9_methods,
        prim_scens,
        30,
        35,
        "inclusive_le",
        "retain_zero_pop",
        2,
        2,
        cv_folds,
    )
    _add_cfg(
        "E04",
        "cross_city_47_folds_primary",
        primary_methods,
        prim_scens,
        30,
        35,
        "inclusive_le",
        "retain_zero_pop",
        2,
        2,
        cv_folds,
    )

    # E05 (Transportation-mode sensitivity: single-mode, two-mode, all-3)
    mode_collections = [
        ("E05_walk_only", ["walking_30m_p35"]),
        ("E05_cycle_only", ["cycling_30m_p35"]),
        ("E05_drive_only", ["driving_30m_p35"]),
        ("E05_walk_cycle", ["walking_30m_p35", "cycling_30m_p35"]),
        ("E05_walk_drive", ["walking_30m_p35", "driving_30m_p35"]),
        ("E05_cycle_drive", ["cycling_30m_p35", "driving_30m_p35"]),
    ]
    for cfg_id, scens in mode_collections:
        _add_cfg(
            "E05",
            cfg_id,
            [
                "B02_support_ranking",
                "B04_single_scenario_exact",
                "M01_pamps_mean",
                "M02_pamps_worst",
            ],
            scens,
            30,
            35,
            "inclusive_le",
            "retain_zero_pop",
            2,
            2,
            cv_folds,
        )

    # E06 (Travel-time sensitivity: 15, 30, 45, 60, 90)
    for t_min in (15, 45, 60, 90):
        scens_t = [f"{m}_{t_min}m_p35" for m in modes]
        _add_cfg(
            "E06",
            f"E06_reselect_{t_min}m_p35",
            [
                "B02_support_ranking",
                "B03_weighted_support_ranking",
                "B04_single_scenario_exact",
                "M01_pamps_mean",
                "M02_pamps_worst",
            ],
            scens_t,
            t_min,
            35,
            "inclusive_le",
            "retain_zero_pop",
            2,
            2,
            cv_folds,
        )

    # E07 (Deficiency-percentile sensitivity + strict_lt + exclude_zero_pop)
    for pct in (20, 25, 30, 40):
        scens_p = [f"{m}_30m_p{pct}" for m in modes]
        _add_cfg(
            "E07",
            f"E07_p{pct}_inclusive",
            [
                "B02_support_ranking",
                "B03_weighted_support_ranking",
                "B04_single_scenario_exact",
                "M01_pamps_mean",
                "M02_pamps_worst",
            ],
            scens_p,
            30,
            pct,
            "inclusive_le",
            "retain_zero_pop",
            2,
            2,
            cv_folds,
        )
    _add_cfg(
        "E07",
        "E07_p35_strict_lt",
        [
            "B02_support_ranking",
            "B03_weighted_support_ranking",
            "B04_single_scenario_exact",
            "M01_pamps_mean",
            "M02_pamps_worst",
        ],
        [f"{m}_30m_p35__strict_lt" for m in modes],
        30,
        35,
        "strict_lt",
        "retain_zero_pop",
        2,
        2,
        cv_folds,
    )
    _add_cfg(
        "E07",
        "E07_p35_exclude_zero_pop",
        [
            "B02_support_ranking",
            "B03_weighted_support_ranking",
            "B04_single_scenario_exact",
            "M01_pamps_mean",
            "M02_pamps_worst",
        ],
        [f"{m}_30m_p35__exclude_zero_pop" for m in modes],
        30,
        35,
        "inclusive_le",
        "exclude_zero_pop",
        2,
        2,
        cv_folds,
    )

    # E08 (Pattern length & selection budget sensitivity)
    for p_len, req_b, feas in [
        (2, 1, True),
        (2, 3, True),
        (3, 1, True),
        (3, 2, True),
        (3, 3, True),
        (4, 1, True),
        (4, 2, False),
    ]:
        _add_cfg(
            "E08",
            f"E08_len{p_len}_k{req_b}",
            [
                "B02_support_ranking",
                "B04_single_scenario_exact",
                "M01_pamps_mean",
                "M02_pamps_worst",
            ],
            prim_scens,
            30,
            35,
            "inclusive_le",
            "retain_zero_pop",
            p_len,
            req_b,
            cv_folds,
            feasible=feas,
        )

    # E09 (Matched ablation studies A-G — derived from E03/E04 + matched variants)
    _add_cfg(
        "E09",
        "E09_matched_ablations_A_to_G",
        all_9_methods,
        prim_scens,
        30,
        35,
        "inclusive_le",
        "retain_zero_pop",
        2,
        2,
        [{"fold_id": "aggregated_47_folds", "train_groups": ["all"], "eval_group": "all"}],
    )

    return pd.DataFrame(rows), configs_meta
