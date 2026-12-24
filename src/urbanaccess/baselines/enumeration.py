"""Deterministic exact enumeration and canonical tie-breaking utilities."""

import hashlib
import itertools
import json
from typing import Callable

from urbanaccess.mining.candidate_pool import CandidatePool


def canonical_pattern_key(
    pattern: tuple[str, ...],
    vocab_index: dict[str, int],
) -> tuple[int, tuple[int, ...]]:
    """Return canonical sort key for a single pattern."""
    return (len(pattern), tuple(vocab_index[it] for it in pattern))


def canonical_selection_sort(
    selection: tuple[tuple[str, ...], ...],
    vocab_index: dict[str, int],
) -> tuple[tuple[str, ...], ...]:
    """Sort patterns inside a selection canonically."""
    return tuple(sorted(selection, key=lambda p: canonical_pattern_key(p, vocab_index)))


def canonical_selection_key(
    selection: tuple[tuple[str, ...], ...],
    vocab_index: dict[str, int],
) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Return lexicographic key for comparing two k-pattern selections."""
    ordered = canonical_selection_sort(selection, vocab_index)
    return tuple(canonical_pattern_key(p, vocab_index) for p in ordered)


def compute_candidate_pool_hash(pool: CandidatePool) -> str:
    """Compute deterministic SHA-256 digest of a CandidatePool's identity and candidates."""
    payload = {
        "partition_id": pool.partition_id,
        "pattern_length": pool.pattern_length,
        "min_support": pool.min_support,
        "scenario_ids": list(pool.scenario_ids),
        "candidates": [list(c) for c in pool.candidates],
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest().upper()


def exact_enumerate_k_subsets(
    candidates: tuple[tuple[str, ...], ...],
    budget: int,
    objective_fn: Callable[[tuple[tuple[str, ...], ...]], float],
    vocab_index: dict[str, int],
    tol: float = 1e-12,
) -> tuple[tuple[tuple[str, ...], ...], float, int, int]:
    """Exhaustively evaluate all k-subsets and return (best_sel, best_val, n_eval, tie_count)."""
    if budget == 0:
        return (), 0.0, 1, 1

    best_val = float("-inf")
    tied_best: list[tuple[tuple[str, ...], ...]] = []
    n_eval = 0

    for combo in itertools.combinations(candidates, budget):
        n_eval += 1
        canon_combo = canonical_selection_sort(combo, vocab_index)
        val = float(objective_fn(canon_combo))
        if val > best_val + tol:
            best_val = val
            tied_best = [canon_combo]
        elif abs(val - best_val) <= tol:
            tied_best.append(canon_combo)

    tied_best.sort(key=lambda sel: canonical_selection_key(sel, vocab_index))
    return tied_best[0], best_val, n_eval, len(tied_best)
