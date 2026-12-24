"""Geographical-group-level aggregation preserving connected components."""

import pandas as pd


def aggregate_city_results_to_groups(
    city_df: pd.DataFrame,
    metric_cols: list[str],
    group_col: str = "eval_group",
) -> pd.DataFrame:
    """Aggregate city-level results to geographical evaluation groups (equal-group unit)."""
    extra_cols = [c for c in ["method_id", "config_id"] if c in city_df.columns]
    by_cols = [*extra_cols, group_col]
    present_metrics = [c for c in metric_cols if c in city_df.columns]
    return city_df.groupby(by_cols, as_index=False, sort=True)[present_metrics].mean()
