"""UrbanAccess Phase D03 frequent pattern mining engine."""

from urbanaccess.mining.apriori import run_apriori
from urbanaccess.mining.candidate_pool import CandidatePool, construct_candidate_pool
from urbanaccess.mining.exhaustive import run_exhaustive
from urbanaccess.mining.fp_growth import FPNode, FPTree, run_fp_growth
from urbanaccess.mining.rules import compute_rule_metrics, generate_association_rules
from urbanaccess.mining.support import (
    compute_min_support_count,
    count_itemset_support,
    sort_itemsets_canonical,
)
from urbanaccess.mining.transactions import (
    TransactionDataset,
    build_transaction_dataset_from_lists,
    load_transactions_from_parquet,
)
from urbanaccess.mining.types import AssociationRule, FrequentItemset, MiningResult
from urbanaccess.mining.verification import (
    dataset_to_boolean_frame,
    run_mlxtend_reference,
    verify_all_miners_agree,
)

__all__ = [
    "AssociationRule",
    "CandidatePool",
    "FPNode",
    "FPTree",
    "FrequentItemset",
    "MiningResult",
    "TransactionDataset",
    "build_transaction_dataset_from_lists",
    "compute_min_support_count",
    "compute_rule_metrics",
    "construct_candidate_pool",
    "count_itemset_support",
    "dataset_to_boolean_frame",
    "generate_association_rules",
    "load_transactions_from_parquet",
    "run_apriori",
    "run_exhaustive",
    "run_fp_growth",
    "run_mlxtend_reference",
    "sort_itemsets_canonical",
    "verify_all_miners_agree",
]
