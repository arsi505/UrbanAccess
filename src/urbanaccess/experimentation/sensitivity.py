"""Sensitivity experiment runners for E05, E06, E07, E08, and population policies."""

from typing import Any

import pandas as pd

from urbanaccess.evaluation import evaluate_frozen_selection
from urbanaccess.experimentation.configuration import (
    ScenarioDatasetCache,
    build_training_pool_and_memberships,
    dispatch_method_selection,
)


def run_cv_configuration(
    cache: ScenarioDatasetCache,
    cv_folds: list[dict[str, Any]],
    experiment_group: str,
    config_id: str,
    scenarios: list[str],
    methods: list[str],
    min_support: float,
    pattern_length: int,
    budget: int,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute one 47-fold grouped-CV configuration across specified methods."""
    city_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    feas_rows: list[dict[str, Any]] = []

    for fold in cv_folds:
        fid = fold["fold_id"]
        eval_grp = fold["eval_group"]
        tr_cities = fold["train_cities"]
        ev_cities = fold["eval_cities"]

        _, pool, mems = build_training_pool_and_memberships(
            cache, scenarios, tr_cities, fid, min_support, pattern_length, budget
        )
        ev_ds = {s: cache.get_subset(s, ev_cities, f"{fid}_eval") for s in scenarios}

        for m_id in methods:
            sel = dispatch_method_selection(m_id, pool, mems, scenarios, budget, seed=seed)
            train_rows.append(
                {
                    "experiment_group": experiment_group,
                    "config_id": config_id,
                    "fold_id": fid,
                    "eval_group": eval_grp,
                    "method_id": m_id,
                    "candidate_count": len(pool.candidates),
                    "requested_budget": budget,
                    "actual_selected_count": sel.actual_selected_count,
                    "selected_patterns": " ; ".join(" + ".join(p) for p in sel.selected_patterns),
                    "train_objective_value": sel.training_objective_value,
                    "optimal_tie_count": sel.optimal_tie_count,
                    "feasibility_status": sel.feasibility_status,
                }
            )
            feas_rows.append(
                {
                    "experiment_group": experiment_group,
                    "config_id": config_id,
                    "fold_id": fid,
                    "method_id": m_id,
                    "candidate_count": len(pool.candidates),
                    "requested_budget": budget,
                    "feasibility_status": sel.feasibility_status,
                }
            )

            if not sel.feasibility_status.startswith("feasible") or budget == 0:
                continue

            ev_res = evaluate_frozen_selection(
                sel.selected_patterns, m_id, sel.method_variant, ev_ds, scenarios
            )
            for _, c_row in ev_res["city_results"].iterrows():
                rec = c_row.to_dict()
                rec["experiment_group"] = experiment_group
                rec["config_id"] = config_id
                rec["fold_id"] = fid
                rec["eval_group"] = eval_grp
                rec["procedure"] = "reselection"
                city_rows.append(rec)

    return city_rows, train_rows, feas_rows


def run_transfer_evaluation(
    cache: ScenarioDatasetCache,
    cv_folds: list[dict[str, Any]],
    primary_train_df: pd.DataFrame,
    experiment_group: str,
    config_id: str,
    target_scenarios: list[str],
    methods: list[str],
) -> list[dict[str, Any]]:
    """Evaluate frozen primary 30m selections on target scenarios without reselecting."""
    city_rows: list[dict[str, Any]] = []
    sel_lookup: dict[tuple[str, str], tuple[tuple[str, ...], ...]] = {}

    for _, row in primary_train_df.iterrows():
        pat_str = str(row["selected_patterns"])
        if not pat_str:
            continue
        pats = tuple(tuple(it.strip() for it in p.split(" + ")) for p in pat_str.split(" ; "))
        sel_lookup[(str(row["fold_id"]), str(row["method_id"]))] = pats

    for fold in cv_folds:
        fid = fold["fold_id"]
        eval_grp = fold["eval_group"]
        ev_cities = fold["eval_cities"]
        ev_ds = {s: cache.get_subset(s, ev_cities, f"{fid}_eval") for s in target_scenarios}

        for m_id in methods:
            pats = sel_lookup.get((fid, m_id))
            if not pats:
                continue
            ev_res = evaluate_frozen_selection(
                pats, m_id, "transfer_from_primary_30m", ev_ds, target_scenarios
            )
            for _, c_row in ev_res["city_results"].iterrows():
                rec = c_row.to_dict()
                rec["experiment_group"] = experiment_group
                rec["config_id"] = config_id
                rec["fold_id"] = fid
                rec["eval_group"] = eval_grp
                rec["procedure"] = "transfer"
                city_rows.append(rec)

    return city_rows
