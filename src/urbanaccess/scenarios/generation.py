"""Parquet transaction materialization helpers for UrbanAccess scenarios."""

from pathlib import Path

import pandas as pd


def save_scenario_transactions_parquet(
    transactions_df: pd.DataFrame,
    output_dir: Path,
    scenario_id: str,
) -> Path:
    """Persist a single scenario's typed binary transactions to Parquet."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{scenario_id}.parquet"
    transactions_df.to_parquet(out_path, index=False, engine="pyarrow")
    return out_path


def load_scenario_transactions_parquet(
    output_dir: Path,
    scenario_id: str,
) -> pd.DataFrame:
    """Load a materialized scenario's binary transactions from Parquet."""
    path = output_dir / f"{scenario_id}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Scenario transactions not found: {path}")
    return pd.read_parquet(path, engine="pyarrow")
