"""Multiple-comparison adjustment procedures (Holm-Bonferroni step-down)."""

import numpy as np


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Compute Holm-Bonferroni step-down adjusted p-values, preserving NaN entries."""
    n_total = len(p_values)
    adjusted = [float("nan")] * n_total
    valid_idx = [i for i, p in enumerate(p_values) if not np.isnan(p)]
    m = len(valid_idx)
    if m == 0:
        return adjusted

    sorted_idx = sorted(valid_idx, key=lambda i: p_values[i])
    running_max = 0.0
    for rank, orig_idx in enumerate(sorted_idx):
        adj = min(1.0, p_values[orig_idx] * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted
