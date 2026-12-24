"""Shared mathematical evaluation primitives for UrbanAccess."""

import itertools
import math

import numpy as np


def ordinary_itemset_support(mask: np.ndarray) -> float:
    """Compute unweighted transaction support for a boolean membership mask."""
    if len(mask) == 0:
        return math.nan
    return float(np.mean(mask, dtype=np.float64))


def weighted_itemset_support(mask: np.ndarray, weights: np.ndarray) -> float:
    """Compute population-weighted itemset support; NaN if total weight is zero."""
    if len(mask) == 0:
        return math.nan
    total_w = float(np.sum(weights, dtype=np.float64))
    if total_w <= 0.0:
        return math.nan
    return float(np.sum(weights[mask], dtype=np.float64) / total_w)


def unweighted_union_coverage(masks: list[np.ndarray] | np.ndarray) -> float:
    """Compute fraction of transactions covered by at least one selected pattern."""
    if len(masks) == 0:
        return 0.0
    stacked = np.asarray(masks, dtype=bool)
    if stacked.ndim == 1:
        union_mask = stacked
    else:
        if stacked.shape[1] == 0:
            return math.nan
        union_mask = np.any(stacked, axis=0)
    return float(np.mean(union_mask, dtype=np.float64)) if len(union_mask) > 0 else math.nan


def weighted_union_coverage(
    masks: list[np.ndarray] | np.ndarray,
    weights: np.ndarray,
) -> float:
    """Compute population-weighted union coverage; NaN if total weight is zero."""
    if len(weights) == 0:
        return math.nan
    total_w = float(np.sum(weights, dtype=np.float64))
    if total_w <= 0.0:
        return math.nan
    if len(masks) == 0:
        return 0.0
    stacked = np.asarray(masks, dtype=bool)
    union_mask = stacked if stacked.ndim == 1 else np.any(stacked, axis=0)
    return float(np.sum(weights[union_mask], dtype=np.float64) / total_w)


def mean_scenario_coverage(per_scenario_coverages: dict[str, float]) -> float:
    """Compute arithmetic mean across scenario coverages (NaN if any undefined)."""
    if not per_scenario_coverages:
        return math.nan
    vals = list(per_scenario_coverages.values())
    if any(math.isnan(v) for v in vals):
        return math.nan
    return float(np.mean(vals, dtype=np.float64))


def worst_case_scenario_coverage(per_scenario_coverages: dict[str, float]) -> float:
    """Compute minimum coverage across scenarios (NaN if any undefined)."""
    if not per_scenario_coverages:
        return math.nan
    vals = list(per_scenario_coverages.values())
    if any(math.isnan(v) for v in vals):
        return math.nan
    return float(min(vals))


def pairwise_weighted_redundancy(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Compute weighted_intersection / weighted_union; NaN if weighted union is zero."""
    union_mask = np.asarray(mask_a, dtype=bool) | np.asarray(mask_b, dtype=bool)
    union_w = float(np.sum(weights[union_mask], dtype=np.float64))
    if union_w <= 0.0:
        return math.nan
    inter_mask = np.asarray(mask_a, dtype=bool) & np.asarray(mask_b, dtype=bool)
    inter_w = float(np.sum(weights[inter_mask], dtype=np.float64))
    return inter_w / union_w


def mean_pairwise_weighted_redundancy(
    masks: list[np.ndarray],
    weights: np.ndarray,
) -> float:
    """Compute mean of defined pairwise weighted redundancies; NaN if <2 patterns or all NaN."""
    if len(masks) < 2:
        return math.nan
    defined: list[float] = []
    for m_a, m_b in itertools.combinations(masks, 2):
        val = pairwise_weighted_redundancy(m_a, m_b, weights)
        if not math.isnan(val):
            defined.append(val)
    if not defined:
        return math.nan
    return float(np.mean(defined, dtype=np.float64))


def city_macro_average_coverage(
    city_ids: np.ndarray,
    scenario_masks: dict[str, list[np.ndarray]],
    weights: np.ndarray,
) -> dict[str, float]:
    """Compute city-level macro-average coverage and mean of city-level worst-case coverage."""
    unique_cities = np.unique(city_ids)
    city_worst_vals: list[float] = []
    per_scen_city_vals: dict[str, list[float]] = {sid: [] for sid in scenario_masks}

    for cid in unique_cities:
        c_idx = city_ids == cid
        c_w = weights[c_idx]
        if float(np.sum(c_w)) <= 0.0:
            continue
        c_scen_covs: list[float] = []
        for sid, masks in scenario_masks.items():
            c_masks = [m[c_idx] for m in masks]
            cov = weighted_union_coverage(c_masks, c_w)
            per_scen_city_vals[sid].append(cov)
            c_scen_covs.append(cov)
        city_worst_vals.append(min(c_scen_covs))

    macro_by_scen = {
        sid: (float(np.mean(vals)) if vals else math.nan)
        for sid, vals in per_scen_city_vals.items()
    }
    return {
        "macro_mean_scenario_coverage": mean_scenario_coverage(macro_by_scen),
        "macro_worst_case_of_means": worst_case_scenario_coverage(macro_by_scen),
        "mean_of_city_worst_case": (
            float(np.mean(city_worst_vals)) if city_worst_vals else math.nan
        ),
    }
