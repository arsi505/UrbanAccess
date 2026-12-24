"""UrbanAccess scenario definitions, catalog, partitions, and storage."""

from urbanaccess.scenarios.catalog import (
    build_alternative_policy_scenarios,
    build_core_scenario_catalog,
    catalog_to_dataframe,
    make_scenario_id,
)
from urbanaccess.scenarios.definitions import (
    CANONICAL_CATEGORIES,
    CANONICAL_ITEM_NAMES,
    CATEGORY_TO_DEFICIT_COL,
    DEFICIT_COLUMNS,
    ScenarioSpec,
)
from urbanaccess.scenarios.generation import (
    load_scenario_transactions_parquet,
    save_scenario_transactions_parquet,
)
from urbanaccess.scenarios.partitions import (
    build_geographical_groups,
    build_grouped_cv_folds,
    build_historical_partition,
    validate_partitions_no_leakage,
)

__all__ = [
    "CANONICAL_CATEGORIES",
    "CANONICAL_ITEM_NAMES",
    "CATEGORY_TO_DEFICIT_COL",
    "DEFICIT_COLUMNS",
    "ScenarioSpec",
    "build_alternative_policy_scenarios",
    "build_core_scenario_catalog",
    "build_geographical_groups",
    "build_grouped_cv_folds",
    "build_historical_partition",
    "catalog_to_dataframe",
    "load_scenario_transactions_parquet",
    "make_scenario_id",
    "save_scenario_transactions_parquet",
    "validate_partitions_no_leakage",
]
