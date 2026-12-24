"""Reusable vectorized pattern membership representation."""

from dataclasses import dataclass

import numpy as np

from urbanaccess.mining.transactions import TransactionDataset
from urbanaccess.mining.verification import dataset_to_boolean_frame


@dataclass(frozen=True)
class ScenarioMembershipMatrix:
    """Aligned boolean pattern membership matrix (n_candidates x n_records) for one scenario."""

    scenario_id: str
    partition_id: str
    vocabulary: tuple[str, ...]
    record_ids: tuple[str, ...]
    city_ids: tuple[str, ...]
    populations: np.ndarray
    candidates: tuple[tuple[str, ...], ...]
    masks: np.ndarray  # shape: (len(candidates), len(record_ids)), dtype=bool

    @property
    def n_records(self) -> int:
        """Return number of aligned tract records."""
        return len(self.record_ids)

    @property
    def n_candidates(self) -> int:
        """Return number of candidate patterns."""
        return len(self.candidates)

    @property
    def total_population(self) -> float:
        """Return sum of aligned population weights."""
        return float(np.sum(self.populations, dtype=np.float64))

    def index_of(self, pattern: tuple[str, ...]) -> int:
        """Return row index of a candidate pattern."""
        return self.candidates.index(pattern)

    def masks_for_selection(self, selected: tuple[tuple[str, ...], ...]) -> list[np.ndarray]:
        """Return list of boolean masks for a selected pattern tuple."""
        return [self.masks[self.index_of(p)] for p in selected]


def build_membership_matrix(
    dataset: TransactionDataset,
    candidates: tuple[tuple[str, ...], ...],
    require_populations: bool = True,
) -> ScenarioMembershipMatrix:
    """Construct vectorized membership masks for all candidates in one scenario."""
    n_tx = dataset.n_transactions
    if dataset.populations:
        if len(dataset.populations) != n_tx:
            raise ValueError("Population length does not match transaction count.")
        pops = np.asarray(dataset.populations, dtype=np.float64)
        if not np.isfinite(pops).all() or (pops < 0).any():
            raise ValueError("Population weights must be finite and nonnegative.")
    elif require_populations and n_tx > 0:
        raise ValueError("Population weights are required but missing from TransactionDataset.")
    else:
        pops = np.zeros(n_tx, dtype=np.float64)

    record_ids = (
        dataset.record_ids if dataset.record_ids else tuple(f"row_{i}" for i in range(n_tx))
    )
    city_ids = dataset.city_ids if dataset.city_ids else tuple("synthetic" for _ in range(n_tx))

    vocab_set = set(dataset.vocabulary)
    vocab_idx = dataset.vocab_index
    for cand in candidates:
        if not cand:
            raise ValueError("Empty candidate pattern is not allowed in membership matrix.")
        unknown = [it for it in cand if it not in vocab_set]
        if unknown:
            raise ValueError(f"Unknown items in candidate {cand}: {unknown}")

    bool_mat = dataset_to_boolean_frame(dataset).to_numpy(dtype=bool)
    masks = np.zeros((len(candidates), n_tx), dtype=bool)
    for c_idx, cand in enumerate(candidates):
        col_indices = [vocab_idx[it] for it in cand]
        masks[c_idx] = bool_mat[:, col_indices].all(axis=1)

    return ScenarioMembershipMatrix(
        scenario_id=dataset.scenario_id,
        partition_id=dataset.partition_id,
        vocabulary=dataset.vocabulary,
        record_ids=record_ids,
        city_ids=city_ids,
        populations=pops,
        candidates=candidates,
        masks=masks,
    )


def build_multi_scenario_memberships(
    datasets: dict[str, TransactionDataset],
    candidates: tuple[tuple[str, ...], ...],
    require_populations: bool = True,
) -> dict[str, ScenarioMembershipMatrix]:
    """Build and alignment-validate membership matrices across multiple scenarios."""
    if not datasets:
        raise ValueError("datasets mapping must not be empty.")

    memberships: dict[str, ScenarioMembershipMatrix] = {}
    ref_records: tuple[str, ...] | None = None
    ref_pops: np.ndarray | None = None
    ref_part: str | None = None

    for sid, ds in datasets.items():
        mm = build_membership_matrix(ds, candidates, require_populations=require_populations)
        if ref_records is None:
            ref_records = mm.record_ids
            ref_pops = mm.populations
            ref_part = mm.partition_id
        else:
            if mm.partition_id != ref_part:
                raise ValueError(
                    f"Partition mismatch across scenarios: {mm.partition_id} != {ref_part}"
                )
            if mm.record_ids != ref_records:
                raise ValueError(f"Record ID alignment mismatch in scenario {sid}")
            assert ref_pops is not None
            if not np.array_equal(mm.populations, ref_pops):
                raise ValueError(f"Population weight alignment mismatch in scenario {sid}")
        memberships[sid] = mm

    return memberships
