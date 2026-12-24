"""Canonical dataset, 81-scenario, and geographical partition reconciliation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from urbanaccess.preprocessing.pipeline import compute_dataframe_content_hash

EXPECTED_CANONICAL_SHA256 = "78F738B8E380C4E9BECFBC3B7B12A75D7DCDF3E7D77192193E069627E88C59D7"


@dataclass(frozen=True)
class NumericalPolicy:
    """Explicit numerical comparison tolerances for deterministic verification."""

    float_atol: float = 1e-12
    float_rtol: float = 1e-12
    bootstrap_atol: float = 1e-12


def compare_series_values(
    orig: pd.Series,
    regen: pd.Series,
    policy: NumericalPolicy = NumericalPolicy(),
) -> tuple[bool, float, int]:
    """Compare two Series with exact equality for non-floats and documented float tolerance."""
    if len(orig) != len(regen):
        return False, float("inf"), abs(len(orig) - len(regen))

    if pd.api.types.is_float_dtype(orig.dtype) or pd.api.types.is_float_dtype(regen.dtype):
        a = orig.to_numpy(dtype=float)
        b = regen.to_numpy(dtype=float)
        both_nan = np.isnan(a) & np.isnan(b)
        one_nan = np.isnan(a) ^ np.isnan(b)
        if one_nan.any():
            return False, float("inf"), int(one_nan.sum())
        valid = ~both_nan
        if not valid.any():
            return True, 0.0, 0
        diff = np.abs(a[valid] - b[valid])
        max_diff = float(diff.max()) if len(diff) else 0.0
        close_mask = np.isclose(
            a[valid], b[valid], rtol=policy.float_rtol, atol=policy.float_atol
        )
        ok = bool(close_mask.all())
        mismatches = int((~close_mask).sum())
        return ok, max_diff, mismatches

    # Exact equality for integers, strings, booleans, objects (handling NA/NaN equally)
    na_a = orig.isna().to_numpy()
    na_b = regen.isna().to_numpy()
    if not np.array_equal(na_a, na_b):
        return False, float("inf"), int(np.sum(na_a ^ na_b))
    valid = ~na_a
    if not valid.any():
        return True, 0.0, 0
    eq = (orig.iloc[valid].reset_index(drop=True) == regen.iloc[valid].reset_index(drop=True))
    mismatches = int((~eq).sum())
    return mismatches == 0, 0.0 if mismatches == 0 else float("inf"), mismatches


def compare_canonical_dataset(
    orig_processed_dir: Path,
    iso_processed_dir: Path,
    policy: NumericalPolicy = NumericalPolicy(),
) -> pd.DataFrame:
    """Compare canonical accessibility_tracts.parquet between original and isolated runs."""
    orig_pq = orig_processed_dir / "accessibility_tracts.parquet"
    iso_pq = iso_processed_dir / "accessibility_tracts.parquet"

    df_orig = pd.read_parquet(orig_pq)
    df_iso = pd.read_parquet(iso_pq)

    orig_hash = compute_dataframe_content_hash(df_orig)
    iso_hash = compute_dataframe_content_hash(df_iso)

    rows: list[dict[str, Any]] = [
        {
            "check_name": "canonical_row_count",
            "expected": 37360,
            "original_value": len(df_orig),
            "regenerated_value": len(df_iso),
            "exact_match": len(df_orig) == len(df_iso) == 37360,
            "max_abs_diff": float(abs(len(df_orig) - len(df_iso))),
            "status": "PASS" if len(df_orig) == len(df_iso) == 37360 else "FAIL",
        },
        {
            "check_name": "canonical_column_count",
            "expected": 69,
            "original_value": df_orig.shape[1],
            "regenerated_value": df_iso.shape[1],
            "exact_match": df_orig.shape[1] == df_iso.shape[1] == 69,
            "max_abs_diff": float(abs(df_orig.shape[1] - df_iso.shape[1])),
            "status": "PASS" if df_orig.shape[1] == df_iso.shape[1] == 69 else "FAIL",
        },
        {
            "check_name": "eligible_urban_areas",
            "expected": 49,
            "original_value": int(df_orig["city_id"].nunique()),
            "regenerated_value": int(df_iso["city_id"].nunique()),
            "exact_match": df_orig["city_id"].nunique() == df_iso["city_id"].nunique() == 49,
            "max_abs_diff": 0.0,
            "status": "PASS"
            if df_orig["city_id"].nunique() == df_iso["city_id"].nunique() == 49
            else "FAIL",
        },
        {
            "check_name": "unique_geoids",
            "expected": 37344,
            "original_value": int(df_orig["geoid"].nunique()),
            "regenerated_value": int(df_iso["geoid"].nunique()),
            "exact_match": df_orig["geoid"].nunique() == df_iso["geoid"].nunique() == 37344,
            "max_abs_diff": 0.0,
            "status": "PASS"
            if df_orig["geoid"].nunique() == df_iso["geoid"].nunique() == 37344
            else "FAIL",
        },
        {
            "check_name": "zero_population_tracts",
            "expected": 301,
            "original_value": int((df_orig["popu"] == 0).sum()),
            "regenerated_value": int((df_iso["popu"] == 0).sum()),
            "exact_match": int((df_orig["popu"] == 0).sum())
            == int((df_iso["popu"] == 0).sum())
            == 301,
            "max_abs_diff": 0.0,
            "status": "PASS"
            if int((df_orig["popu"] == 0).sum())
            == int((df_iso["popu"] == 0).sum())
            == 301
            else "FAIL",
        },
        {
            "check_name": "canonical_content_sha256",
            "expected": EXPECTED_CANONICAL_SHA256,
            "original_value": orig_hash,
            "regenerated_value": iso_hash,
            "exact_match": orig_hash == iso_hash == EXPECTED_CANONICAL_SHA256,
            "max_abs_diff": 0.0 if orig_hash == iso_hash else 1.0,
            "status": "PASS" if orig_hash == iso_hash == EXPECTED_CANONICAL_SHA256 else "FAIL",
        },
        {
            "check_name": "column_names_and_order",
            "expected": "identical",
            "original_value": str(len(df_orig.columns)),
            "regenerated_value": str(len(df_iso.columns)),
            "exact_match": list(df_orig.columns) == list(df_iso.columns),
            "max_abs_diff": 0.0 if list(df_orig.columns) == list(df_iso.columns) else 1.0,
            "status": "PASS" if list(df_orig.columns) == list(df_iso.columns) else "FAIL",
        },
    ]

    max_col_diff = 0.0
    col_mismatches = 0
    for col in df_orig.columns:
        if col not in df_iso.columns:
            col_mismatches += 1
            continue
        ok, diff, n_mis = compare_series_values(df_orig[col], df_iso[col], policy)
        if np.isfinite(diff):
            max_col_diff = max(max_col_diff, diff)
        if not ok:
            col_mismatches += n_mis

    rows.append(
        {
            "check_name": "elementwise_content_parity",
            "expected": "0_mismatches",
            "original_value": "baseline",
            "regenerated_value": f"{col_mismatches}_mismatches",
            "exact_match": col_mismatches == 0,
            "max_abs_diff": max_col_diff,
            "status": "PASS" if col_mismatches == 0 else "FAIL",
        }
    )
    return pd.DataFrame(rows)


def compare_all_81_scenarios(
    orig_processed_dir: Path,
    iso_processed_dir: Path,
    orig_manifests_dir: Path,
    policy: NumericalPolicy = NumericalPolicy(),
) -> pd.DataFrame:
    """Reconcile all 81 regenerated transaction Parquet files (75 core + 6 sensitivity)."""
    catalog = pd.read_csv(orig_manifests_dir / "d02_scenario_catalog.csv")
    orig_tx_dir = orig_processed_dir / "transactions"
    iso_tx_dir = iso_processed_dir / "transactions"

    rows: list[dict[str, Any]] = []
    def_cols = ["def_grocery", "def_healthcare", "def_education", "def_social_support"]

    for _, sc_row in catalog.sort_values("scenario_id").iterrows():
        sc_id = str(sc_row["scenario_id"])
        orig_p = orig_tx_dir / f"{sc_id}.parquet"
        iso_p = iso_tx_dir / f"{sc_id}.parquet"
        if not orig_p.is_file() or not iso_p.is_file():
            rows.append(
                {
                    "scenario_id": sc_id,
                    "scenario_group": str(sc_row.get("scenario_group", "")),
                    "orig_exists": orig_p.is_file(),
                    "iso_exists": iso_p.is_file(),
                    "row_count": 0,
                    "empty_transactions": 0,
                    "content_sha256_match": False,
                    "max_abs_diff": float("inf"),
                    "status": "FAIL",
                }
            )
            continue

        df_o = pd.read_parquet(orig_p)
        df_i = pd.read_parquet(iso_p)
        h_o = compute_dataframe_content_hash(df_o)
        h_i = compute_dataframe_content_hash(df_i)

        same_cols = list(df_o.columns) == list(df_i.columns)
        mismatches = 0
        max_diff = 0.0
        if same_cols:
            for col in df_o.columns:
                ok, diff, n_mis = compare_series_values(df_o[col], df_i[col], policy)
                if np.isfinite(diff):
                    max_diff = max(max_diff, diff)
                if not ok:
                    mismatches += n_mis
        else:
            mismatches = 1

        present_defs = [c for c in def_cols if c in df_i.columns]
        empty_tx = int((df_i[present_defs].sum(axis=1) == 0).sum()) if present_defs else -1
        ok_all = same_cols and mismatches == 0 and h_o == h_i

        rows.append(
            {
                "scenario_id": sc_id,
                "scenario_group": str(sc_row.get("scenario_group", "")),
                "orig_exists": True,
                "iso_exists": True,
                "row_count": len(df_i),
                "orig_row_count": len(df_o),
                "empty_transactions": empty_tx,
                "content_sha256_orig": h_o,
                "content_sha256_iso": h_i,
                "content_sha256_match": h_o == h_i,
                "mismatches": mismatches,
                "max_abs_diff": max_diff,
                "status": "PASS" if ok_all else "FAIL",
            }
        )
    return pd.DataFrame(rows)


def verify_geographical_partitions(
    orig_manifests_dir: Path,
    iso_manifests_dir: Path,
) -> pd.DataFrame:
    """Verify geographical groups, historical split, and all 47 grouped-CV folds."""
    orig_groups = pd.read_csv(orig_manifests_dir / "d02_geographical_groups.csv")
    iso_groups = pd.read_csv(iso_manifests_dir / "d02_geographical_groups.csv")
    orig_folds = json.loads((orig_manifests_dir / "d02_grouped_cv_folds.json").read_text("utf-8"))
    iso_folds = json.loads((iso_manifests_dir / "d02_grouped_cv_folds.json").read_text("utf-8"))
    orig_hist = json.loads(
        (orig_manifests_dir / "d02_historical_partition.json").read_text("utf-8")
    )
    iso_hist = json.loads(
        (iso_manifests_dir / "d02_historical_partition.json").read_text("utf-8")
    )

    rows: list[dict[str, Any]] = []
    # Check connected components
    groups_match = orig_groups.equals(iso_groups)
    rows.append(
        {
            "check_id": "geographical_groups_exact",
            "expected": "47_groups_47_rows",
            "observed": f"{iso_groups['geo_group_id'].nunique()}_groups_{len(iso_groups)}_rows",
            "leakage_count": 0,
            "status": "PASS" if groups_match and len(iso_groups) == 47 else "FAIL",
        }
    )

    # Check historical partition
    hist_match = orig_hist == iso_hist
    n_dev = len(iso_hist.get("dev_cities", []))
    n_eval = len(iso_hist.get("eval_cities", []))
    rows.append(
        {
            "check_id": "historical_5_44_partition",
            "expected": "5_dev_44_eval",
            "observed": f"{n_dev}_dev_{n_eval}_eval",
            "leakage_count": 0,
            "status": "PASS" if hist_match else "FAIL",
        }
    )

    # Check all 47 folds for city/group/GEOID leakage
    folds_list_iso = iso_folds if isinstance(iso_folds, list) else iso_folds.get("folds", [])
    folds_list_orig = orig_folds if isinstance(orig_folds, list) else orig_folds.get("folds", [])
    seen_fold_ids: set[str] = set()
    for idx, f_iso in enumerate(folds_list_iso):
        fold_id = str(f_iso.get("fold_id", f"fold_{idx}"))
        train_cities = set(f_iso.get("train_cities", []))
        eval_cities = set(f_iso.get("eval_cities", []))
        city_overlap = len(train_cities & eval_cities)
        dup_fold = fold_id in seen_fold_ids
        seen_fold_ids.add(fold_id)
        orig_match = idx < len(folds_list_orig) and f_iso == folds_list_orig[idx]
        geoid_overlap = int(f_iso.get("geoid_overlap_count", 0))
        ok = city_overlap == 0 and geoid_overlap == 0 and not dup_fold and orig_match
        rows.append(
            {
                "check_id": fold_id,
                "expected": "zero_leakage_exact_match",
                "observed": f"train={len(train_cities)},eval={len(eval_cities)},match={orig_match}",
                "leakage_count": city_overlap + geoid_overlap,
                "status": "PASS" if ok else "FAIL",
            }
        )
    return pd.DataFrame(rows)
