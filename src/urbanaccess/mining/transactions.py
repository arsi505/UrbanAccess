"""Transaction loading and canonical itemset representation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from urbanaccess.scenarios.definitions import CANONICAL_ITEM_NAMES, DEFICIT_COLUMNS


@dataclass(frozen=True)
class TransactionDataset:
    """Validated transaction database preserving empty rows, multiplicities, and weights."""

    transactions: tuple[tuple[str, ...], ...]
    vocabulary: tuple[str, ...]
    scenario_id: str
    partition_id: str
    record_ids: tuple[str, ...] = ()
    city_ids: tuple[str, ...] = ()
    geoids: tuple[str, ...] = ()
    populations: tuple[float, ...] = ()

    @property
    def n_transactions(self) -> int:
        """Return total number of transactions (including empty transactions)."""
        return len(self.transactions)

    @property
    def vocab_index(self) -> dict[str, int]:
        """Return mapping from item label to canonical index."""
        return {item: idx for idx, item in enumerate(self.vocabulary)}


def build_transaction_dataset_from_lists(
    raw_transactions: Iterable[Iterable[str]],
    vocabulary: tuple[str, ...] = CANONICAL_ITEM_NAMES,
    scenario_id: str = "synthetic",
    partition_id: str = "synthetic",
) -> TransactionDataset:
    """Validate and canonicalize an iterable of item collections into a TransactionDataset."""
    vocab_set = set(vocabulary)
    order = {item: idx for idx, item in enumerate(vocabulary)}

    canonical_txs: list[tuple[str, ...]] = []
    for idx, tx in enumerate(raw_transactions):
        items = list(tx)
        if len(items) != len(set(items)):
            raise ValueError(f"Duplicate item within transaction index {idx}: {items}")
        unknown = [it for it in items if it not in vocab_set]
        if unknown:
            raise ValueError(f"Unknown items in transaction index {idx}: {unknown}")
        canonical_txs.append(tuple(sorted(items, key=order.__getitem__)))

    return TransactionDataset(
        transactions=tuple(canonical_txs),
        vocabulary=vocabulary,
        scenario_id=scenario_id,
        partition_id=partition_id,
    )


def load_transactions_from_parquet(
    parquet_path: Path,
    scenario_id: str | None = None,
    city_ids: Iterable[str] | None = None,
    partition_id: str = "full",
) -> TransactionDataset:
    """Load frozen D02 scenario transactions with optional training-city isolation."""
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Transaction Parquet not found: {parquet_path}")

    df = pd.read_parquet(parquet_path, engine="pyarrow")
    required_cols = ["record_id", "city_id", "geoid", "scenario_id", "popu", *DEFICIT_COLUMNS]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required transaction columns: {missing}")

    if city_ids is not None:
        allowed = set(city_ids)
        df = df[df["city_id"].isin(allowed)].copy()

    # Deterministic ordering by city_id, geoid
    df = df.sort_values(["city_id", "geoid"], kind="mergesort").reset_index(drop=True)

    # Validate binary values
    for col in DEFICIT_COLUMNS:
        vals = set(df[col].unique().tolist())
        if not vals.issubset({0, 1}):
            raise ValueError(f"Non-binary values in {col}: {vals}")

    mat = df[list(DEFICIT_COLUMNS)].to_numpy(dtype=bool)
    txs: list[tuple[str, ...]] = []
    for row in mat:
        items = tuple(CANONICAL_ITEM_NAMES[i] for i in range(len(CANONICAL_ITEM_NAMES)) if row[i])
        txs.append(items)

    resolved_scenario = scenario_id or (
        str(df["scenario_id"].iloc[0]) if len(df) > 0 else parquet_path.stem
    )

    return TransactionDataset(
        transactions=tuple(txs),
        vocabulary=CANONICAL_ITEM_NAMES,
        scenario_id=resolved_scenario,
        partition_id=partition_id,
        record_ids=tuple(df["record_id"].astype(str).tolist()),
        city_ids=tuple(df["city_id"].astype(str).tolist()),
        geoids=tuple(df["geoid"].astype(str).tolist()),
        populations=tuple(df["popu"].astype(float).tolist()),
    )
