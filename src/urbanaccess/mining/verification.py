"""External mlxtend and cross-algorithm verification utilities."""

from typing import Any

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori as mlxtend_apriori
from mlxtend.frequent_patterns import fpgrowth as mlxtend_fpgrowth

from urbanaccess.mining.apriori import run_apriori
from urbanaccess.mining.exhaustive import run_exhaustive
from urbanaccess.mining.fp_growth import run_fp_growth
from urbanaccess.mining.support import compute_min_support_count
from urbanaccess.mining.transactions import TransactionDataset


def dataset_to_boolean_frame(dataset: TransactionDataset) -> pd.DataFrame:
    """Convert TransactionDataset into an N x |V| boolean DataFrame preserving empty rows."""
    vocab_idx = dataset.vocab_index
    mat = np.zeros((dataset.n_transactions, len(dataset.vocabulary)), dtype=bool)
    for row_idx, tx in enumerate(dataset.transactions):
        for item in tx:
            mat[row_idx, vocab_idx[item]] = True
    return pd.DataFrame(mat, columns=list(dataset.vocabulary))


def run_mlxtend_reference(
    dataset: TransactionDataset,
    min_support: float,
    max_length: int | None = None,
    method: str = "apriori",
) -> dict[tuple[str, ...], tuple[int, float]]:
    """Run mlxtend Apriori or FP-Growth and return canonical itemset -> (count, support)."""
    if dataset.n_transactions == 0:
        return {}

    df_bool = dataset_to_boolean_frame(dataset)
    # Adjust min_support slightly downward by 1e-12 only for exact integer-count boundary parity
    eff_min_sup = (
        compute_min_support_count(dataset.n_transactions, min_support) - 1e-9
    ) / dataset.n_transactions

    if method == "apriori":
        res = mlxtend_apriori(
            df_bool, min_support=eff_min_sup, use_colnames=True, max_len=max_length
        )
    elif method == "fpgrowth":
        res = mlxtend_fpgrowth(
            df_bool, min_support=eff_min_sup, use_colnames=True, max_len=max_length
        )
    else:
        raise ValueError(f"Unsupported mlxtend method: {method}")

    vocab_idx = dataset.vocab_index
    out: dict[tuple[str, ...], tuple[int, float]] = {}
    for _, row in res.iterrows():
        pat = tuple(sorted(row["itemsets"], key=vocab_idx.__getitem__))
        supp = float(row["support"])
        cnt = int(round(supp * dataset.n_transactions))
        out[pat] = (cnt, supp)
    return out


def verify_all_miners_agree(
    dataset: TransactionDataset,
    min_support: float = 0.05,
    max_length: int | None = None,
    include_mlxtend: bool = True,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Verify exact itemset and support-count agreement across custom and mlxtend miners."""
    res_ap = run_apriori(dataset, min_support=min_support, max_length=max_length)
    res_fp = run_fp_growth(dataset, min_support=min_support, max_length=max_length)
    res_ex = run_exhaustive(dataset, min_support=min_support, max_length=max_length)

    map_ap = res_ap.as_count_map()
    map_fp = res_fp.as_count_map()
    map_ex = res_ex.as_count_map()

    custom_agree = (map_ap == map_fp == map_ex)

    mlx_ap_agree = True
    mlx_fp_agree = True
    max_rel_diff = 0.0

    if include_mlxtend:
        mlx_ap = run_mlxtend_reference(dataset, min_support, max_length, method="apriori")
        mlx_fp = run_mlxtend_reference(dataset, min_support, max_length, method="fpgrowth")

        mlx_ap_counts = {k: v[0] for k, v in mlx_ap.items()}
        mlx_fp_counts = {k: v[0] for k, v in mlx_fp.items()}
        mlx_ap_agree = (map_ex == mlx_ap_counts)
        mlx_fp_agree = (map_ex == mlx_fp_counts)

        if dataset.n_transactions > 0:
            for k, cnt in map_ex.items():
                rel_ex = cnt / dataset.n_transactions
                if k in mlx_ap:
                    max_rel_diff = max(max_rel_diff, abs(rel_ex - mlx_ap[k][1]))
                if k in mlx_fp:
                    max_rel_diff = max(max_rel_diff, abs(rel_ex - mlx_fp[k][1]))

    return {
        "scenario_id": dataset.scenario_id,
        "partition_id": dataset.partition_id,
        "n_transactions": dataset.n_transactions,
        "min_support": min_support,
        "max_length": max_length if max_length is not None else len(dataset.vocabulary),
        "frequent_count": len(map_ex),
        "custom_agree": custom_agree,
        "mlxtend_apriori_agree": mlx_ap_agree,
        "mlxtend_fpgrowth_agree": mlx_fp_agree,
        "max_relative_support_diff": max_rel_diff,
        "within_tolerance": max_rel_diff <= tol,
    }
