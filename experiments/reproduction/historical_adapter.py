"""Historical reproduction adapter using production UrbanAccess modules."""

from pathlib import Path
from typing import Any

from urbanaccess.baselines import build_multi_scenario_memberships, select_patterns
from urbanaccess.evaluation import compare_methods_paired, evaluate_frozen_selection
from urbanaccess.mining import construct_candidate_pool, load_transactions_from_parquet

HISTORICAL_TO_PROD_METHOD = {
    "support": ("B02_support_ranking", {"variant": "nominal"}),
    "weighted_support": ("B03_weighted_support_ranking", {"variant": "nominal"}),
    "nominal_exact": ("B04_single_scenario_exact", {}),
    "mean_exact": ("M01_pamps_mean", {}),
    "robust_exact": ("M02_pamps_worst", {}),
}


def reproduce_five_city_loco(
    tx_dir: Path,
    dev_cities: list[str],
    scenarios: list[str],
    min_support: float = 0.05,
    pattern_length: int = 2,
    budget: int = 2,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Reproduce Experiment A: 5-city leave-one-city-out cross-validation."""
    folds_out: dict[str, dict[str, Any]] = {}
    for held_out in dev_cities:
        train_cities = [c for c in dev_cities if c != held_out]
        tr_ds = {
            s: load_transactions_from_parquet(
                tx_dir / f"{s}.parquet",
                scenario_id=s,
                city_ids=train_cities,
                partition_id=f"loco_{held_out}",
            )
            for s in scenarios
        }
        ev_ds = {
            s: load_transactions_from_parquet(
                tx_dir / f"{s}.parquet",
                scenario_id=s,
                city_ids=[held_out],
                partition_id=f"loco_{held_out}_eval",
            )
            for s in scenarios
        }
        pool = construct_candidate_pool(
            list(tr_ds.values()), min_support=min_support, pattern_length=pattern_length
        )
        mems = build_multi_scenario_memberships(tr_ds, pool.candidates)

        folds_out[held_out] = {}
        for h_name, (prod_id, cfg) in HISTORICAL_TO_PROD_METHOD.items():
            full_cfg = {**cfg, "nominal_scenario": scenarios[0]}
            sel = select_patterns(prod_id, pool, mems, scenarios, budget, full_cfg)
            ev_res = evaluate_frozen_selection(
                sel.selected_patterns, prod_id, sel.method_variant, ev_ds, scenarios
            )
            c_row = ev_res["city_results"].iloc[0].to_dict()
            folds_out[held_out][h_name] = {
                "selected_patterns": sel.selected_patterns,
                "worst": float(c_row["worst_coverage"]),
                "mean": float(c_row["mean_coverage"]),
                "unweighted_worst": float(c_row["unweighted_worst_coverage"]),
                "overlap": float(c_row["mean_pairwise_redundancy"]),
                "mode_coverage": [float(c_row[f"cov_{s}"]) for s in scenarios],
            }

    summary: dict[str, Any] = {}
    for h_name in HISTORICAL_TO_PROD_METHOD:
        summary[h_name] = {
            "worst": sum(folds_out[c][h_name]["worst"] for c in dev_cities) / len(dev_cities),
            "mean": sum(folds_out[c][h_name]["mean"] for c in dev_cities) / len(dev_cities),
            "unweighted_worst": sum(folds_out[c][h_name]["unweighted_worst"] for c in dev_cities)
            / len(dev_cities),
            "overlap": sum(folds_out[c][h_name]["overlap"] for c in dev_cities) / len(dev_cities),
        }
    return folds_out, summary


def reproduce_external_and_sensitivity(
    tx_dir: Path,
    dev_cities: list[str],
    external_cities: list[str],
    times: list[int] = [15, 30, 45],
    min_support: float = 0.05,
    pattern_length: int = 2,
    budget: int = 2,
) -> tuple[
    dict[str, tuple[tuple[str, ...], ...]],
    dict[str, dict[int, dict[str, Any]]],
    dict[str, Any],
]:
    """Reproduce Experiment B (44 external cities at 30m) and Experiment C (15/30/45m transfer)."""
    prim_scens = ["walking_30m_p35", "cycling_30m_p35", "driving_30m_p35"]
    tr_ds = {
        s: load_transactions_from_parquet(
            tx_dir / f"{s}.parquet",
            scenario_id=s,
            city_ids=dev_cities,
            partition_id="historical_dev",
        )
        for s in prim_scens
    }
    pool = construct_candidate_pool(
        list(tr_ds.values()), min_support=min_support, pattern_length=pattern_length
    )
    mems = build_multi_scenario_memberships(tr_ds, pool.candidates)

    fitted_selections: dict[str, tuple[tuple[str, ...], ...]] = {}
    for h_name, (prod_id, cfg) in HISTORICAL_TO_PROD_METHOD.items():
        full_cfg = {**cfg, "nominal_scenario": prim_scens[0]}
        sel = select_patterns(prod_id, pool, mems, prim_scens, budget, full_cfg)
        fitted_selections[h_name] = sel.selected_patterns

    ext_summary: dict[str, dict[int, dict[str, Any]]] = {h: {} for h in HISTORICAL_TO_PROD_METHOD}
    city_dfs_30m: dict[str, Any] = {}

    for t in times:
        scens_t = [f"walking_{t}m_p35", f"cycling_{t}m_p35", f"driving_{t}m_p35"]
        ev_ds_t = {
            s: load_transactions_from_parquet(
                tx_dir / f"{s}.parquet",
                scenario_id=s,
                city_ids=external_cities,
                partition_id=f"historical_ext_{t}m",
            )
            for s in scens_t
        }
        for h_name, (prod_id, cfg) in HISTORICAL_TO_PROD_METHOD.items():
            ev_res = evaluate_frozen_selection(
                fitted_selections[h_name],
                prod_id,
                str(cfg.get("variant", "exact")),
                ev_ds_t,
                scens_t,
            )
            aggs = ev_res["aggregations"]
            ext_summary[h_name][t] = {
                "worst": aggs["D_macro_city_worst_coverage"],
                "mean": aggs["B_macro_city_mean_coverage"],
                "overlap": aggs["macro_mean_redundancy"],
                "n_cities": len(ev_res["city_results"]),
                "mode_coverage": [aggs["macro_by_scenario"][s] for s in scens_t],
            }
            if t == 30:
                city_dfs_30m[h_name] = ev_res["city_results"]

    paired_30m = {
        f"robust_vs_{base}": compare_methods_paired(
            city_dfs_30m["robust_exact"], city_dfs_30m[base], metric_col="worst_coverage"
        )
        for base in ["support", "weighted_support", "nominal_exact", "mean_exact"]
    }
    return fitted_selections, ext_summary, paired_30m
