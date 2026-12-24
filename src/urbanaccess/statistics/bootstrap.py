"""Conditional geographical-group block bootstrap uncertainty estimation."""

from typing import Any

import numpy as np
import pandas as pd


def block_bootstrap_paired_diff(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    unit_col: str,
    block_col: str,
    metric_col: str,
    n_resamples: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Resample geographical-group blocks with replacement to form conditional percentile CIs."""
    cols = [unit_col, metric_col] if unit_col == block_col else [unit_col, block_col, metric_col]
    on_cols = [unit_col] if unit_col == block_col else [unit_col, block_col]
    merged = pd.merge(
        df_a[cols],
        df_b[cols],
        on=on_cols,
        suffixes=("_a", "_b"),
    ).dropna()

    if len(merged) == 0:
        return {
            "n_blocks": 0,
            "n_units": 0,
            "n_resamples": n_resamples,
            "observed_mean_diff": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "ci_method": "conditional_group_block_percentile_bootstrap",
            "seed": seed,
        }

    merged["diff"] = merged[f"{metric_col}_a"] - merged[f"{metric_col}_b"]
    blocks = [
        grp["diff"].to_numpy(dtype=np.float64) for _, grp in merged.groupby(block_col, sort=True)
    ]
    n_blocks = len(blocks)
    obs_mean = float(merged["diff"].mean())

    if float(np.max(np.abs(merged["diff"].to_numpy()))) <= 1e-12:
        return {
            "n_blocks": n_blocks,
            "n_units": int(len(merged)),
            "n_resamples": n_resamples,
            "observed_mean_diff": 0.0,
            "ci_lower": 0.0,
            "ci_upper": 0.0,
            "ci_method": "conditional_group_block_percentile_bootstrap_exact_zero",
            "seed": seed,
        }

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_resamples, dtype=np.float64)
    for r in range(n_resamples):
        idx = rng.integers(0, n_blocks, size=n_blocks)
        sampled = np.concatenate([blocks[i] for i in idx])
        boot_means[r] = float(np.mean(sampled))

    lo, hi = np.percentile(boot_means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "n_blocks": n_blocks,
        "n_units": int(len(merged)),
        "n_resamples": n_resamples,
        "observed_mean_diff": obs_mean,
        "ci_lower": float(lo),
        "ci_upper": float(hi),
        "ci_method": "conditional_group_block_percentile_bootstrap",
        "seed": seed,
    }
