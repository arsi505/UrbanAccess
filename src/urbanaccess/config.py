"""Configuration loading and structural validation for UrbanAccess."""

from math import comb
from pathlib import Path
from typing import Any

import yaml

from urbanaccess.paths import get_project_paths

REQUIRED_DATA_KEYS = ("dataset", "spatial", "scenarios", "deficiency")
REQUIRED_MINING_KEYS = ("mining", "selection")
REQUIRED_EXPERIMENT_KEYS = ("experiment",)


def load_yaml_config(path: Path) -> dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration file must contain a mapping: {path}")
    return data


def _require_keys(config: dict[str, Any], required_keys: tuple[str, ...], name: str) -> None:
    missing = [key for key in required_keys if key not in config]
    if missing:
        raise ValueError(f"Missing required keys in {name}: {', '.join(missing)}")


def validate_configs(
    data_cfg: dict[str, Any],
    mining_cfg: dict[str, Any],
    experiment_cfg: dict[str, Any],
) -> None:
    """Validate required fields and budget constraints across configuration files."""
    _require_keys(data_cfg, REQUIRED_DATA_KEYS, "data_config.yaml")
    _require_keys(mining_cfg, REQUIRED_MINING_KEYS, "mining_config.yaml")
    _require_keys(experiment_cfg, REQUIRED_EXPERIMENT_KEYS, "experiment_config.yaml")

    categories = data_cfg["spatial"].get("service_categories", [])
    if not categories:
        raise ValueError("spatial.service_categories must not be empty.")

    primary_len = mining_cfg["mining"].get("primary_pattern_length")
    budget = mining_cfg["selection"].get("primary_budget")
    if not isinstance(primary_len, int) or primary_len < 1 or primary_len > len(categories):
        raise ValueError(
            f"mining.primary_pattern_length ({primary_len}) must be between 1 and "
            f"{len(categories)}."
        )

    max_possible = comb(len(categories), primary_len)
    if not isinstance(budget, int) or budget < 1 or budget > max_possible:
        raise ValueError(
            f"selection.primary_budget ({budget}) exceeds maximum possible patterns "
            f"({max_possible}) for pattern length {primary_len} over {len(categories)} services."
        )


def load_all_configs(configs_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load and validate data, mining, and experiment configurations."""
    base_dir = configs_dir or get_project_paths().configs
    data_cfg = load_yaml_config(base_dir / "data_config.yaml")
    mining_cfg = load_yaml_config(base_dir / "mining_config.yaml")
    experiment_cfg = load_yaml_config(base_dir / "experiment_config.yaml")
    validate_configs(data_cfg, mining_cfg, experiment_cfg)
    return {
        "data": data_cfg,
        "mining": mining_cfg,
        "experiment": experiment_cfg,
    }
