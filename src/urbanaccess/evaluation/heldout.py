"""Held-out evaluation engine for frozen training-selected pattern sets."""

import math
from typing import Any

import numpy as np
import pandas as pd

from urbanaccess.baselines.membership import build_multi_scenario_memberships
from urbanaccess.evaluation.aggregation import (
    compute_all_aggregations,
    compute_city_scenario_metrics,
)
from urbanaccess.evaluation.primitives import (
    mean_pairwise_weighted_redundancy,
    weighted_union_coverage,
)
from urbanaccess.mining.transactions import TransactionDataset


def evaluate_frozen_selection(
    selected_patterns: tuple[tuple[str, ...], ...],
    method_id: str,
    method_variant: str,
    eval_datasets: dict[str, TransactionDataset],
    scenarios: list[str],
    exclude_geoids: set[str] | None = None,
) -> dict[str, Any]:
    """Evaluate frozen selected patterns on evaluation records without modifying selection."""
    if not scenarios:
        raise ValueError("scenarios must not be empty.")

    # Filter out excluded GEOIDs if specified (e.g., dev GEOIDs), without mutating input datasets
    filtered_datasets: dict[str, TransactionDataset] = {}
    for sid in scenarios:
        ds = eval_datasets[sid]
        if exclude_geoids:
            keep_idx = [i for i, g in enumerate(ds.geoids) if g not in exclude_geoids]
            from dataclasses import replace

            filtered_datasets[sid] = replace(
                ds,
                transactions=tuple(ds.transactions[i] for i in keep_idx),
                record_ids=tuple(ds.record_ids[i] for i in keep_idx),
                city_ids=tuple(ds.city_ids[i] for i in keep_idx),
                geoids=tuple(ds.geoids[i] for i in keep_idx),
                populations=tuple(ds.populations[i] for i in keep_idx),
            )
        else:
            filtered_datasets[sid] = ds

    if not selected_patterns:
        return {
            "method_id": method_id,
            "method_variant": method_variant,
            "selected_patterns": (),
            "city_results": pd.DataFrame(),
            "aggregations": {},
        }

    mems = build_multi_scenario_memberships(filtered_datasets, selected_patterns)
    ref_mm = mems[scenarios[0]]
    city_arr = np.asarray(ref_mm.city_ids)
    unique_cities = sorted(set(ref_mm.city_ids))

    city_rows: list[dict[str, Any]] = []
    for cid in unique_cities:
        c_idx = city_arr == cid
        c_w = ref_mm.populations[c_idx]
        if float(np.sum(c_w)) <= 0.0:
            continue
        scen_masks = {
            sid: [mems[sid].masks[p_i][c_idx] for p_i in range(len(selected_patterns))]
            for sid in scenarios
        }
        c_row = compute_city_scenario_metrics(cid, scen_masks, c_w, scenarios)

        # Mean pairwise redundancy across scenarios (matching historical overlap definition)
        scen_reds: list[float] = []
        for sid in scenarios:
            r_val = mean_pairwise_weighted_redundancy(scen_masks[sid], c_w)
            if not math.isnan(r_val):
                scen_reds.append(r_val)
        c_row["mean_pairwise_redundancy"] = (
            float(np.mean(scen_reds)) if scen_reds else math.nan
        )
        c_row["method_id"] = method_id
        c_row["method_variant"] = method_variant
        city_rows.append(c_row)

    city_df = pd.DataFrame(city_rows)
    pooled_covs = {
        sid: weighted_union_coverage(
            [mems[sid].masks[p_i] for p_i in range(len(selected_patterns))],
            mems[sid].populations,
        )
        for sid in scenarios
    }
    aggs = compute_all_aggregations(city_df, pooled_covs, scenarios)
    aggs["macro_mean_redundancy"] = (
        float(city_df["mean_pairwise_redundancy"].dropna().mean())
        if len(city_df) > 0 and city_df["mean_pairwise_redundancy"].notna().any()
        else math.nan
    )

    return {
        "method_id": method_id,
        "method_variant": method_variant,
        "selected_patterns": selected_patterns,
        "city_results": city_df,
        "aggregations": aggs,
    }
