"""Infrastructure tests for UrbanAccess Phase D00."""

import importlib
from pathlib import Path

import pytest

import urbanaccess
from urbanaccess.config import load_all_configs, validate_configs
from urbanaccess.paths import get_project_paths, get_repo_root


def test_package_import() -> None:
    """Verify that the urbanaccess package imports cleanly."""
    assert urbanaccess.__version__ == "0.1.0"


def test_repository_path_resolution() -> None:
    """Verify canonical repository directories exist and resolve properly."""
    root = get_repo_root()
    assert (root / "pyproject.toml").is_file()

    paths = get_project_paths(root)
    expected_dirs = [
        paths.configs,
        paths.data_raw,
        paths.data_interim,
        paths.data_processed,
        paths.data_manifests,
        paths.results_audits,
        paths.results_metrics,
        paths.results_tables,
        paths.results_figures,
        paths.results_logs,
        paths.preliminary,
        paths.docs,
        paths.tests,
    ]
    for directory in expected_dirs:
        assert Path(directory).is_dir(), f"Missing directory: {directory}"


def test_configuration_loading_and_required_fields() -> None:
    """Verify all YAML configurations load and contain required D00 defaults."""
    configs = load_all_configs()
    data_cfg = configs["data"]
    mining_cfg = configs["mining"]
    exp_cfg = configs["experiment"]

    assert data_cfg["spatial"]["unit"] == "census_tract"
    assert len(data_cfg["spatial"]["service_categories"]) == 4
    assert data_cfg["scenarios"]["primary_travel_time_minutes"] == 30
    assert data_cfg["deficiency"]["primary_percentile"] == 35

    assert mining_cfg["mining"]["min_support"] == 0.05
    assert mining_cfg["mining"]["primary_pattern_length"] == 2
    assert mining_cfg["selection"]["primary_budget"] == 2
    assert mining_cfg["selection"]["population_weighting"] is True

    assert exp_cfg["experiment"]["random_seed"] == 42


def test_budget_validation_rejects_oversized_budget() -> None:
    """Four services permit only one 4-item pattern; budget > 1 must fail validation."""
    configs = load_all_configs()
    data_cfg = configs["data"]
    mining_cfg = {
        "mining": dict(configs["mining"]["mining"], primary_pattern_length=4),
        "selection": dict(configs["mining"]["selection"], primary_budget=2),
    }
    with pytest.raises(ValueError, match="exceeds maximum possible patterns"):
        validate_configs(data_cfg, mining_cfg, configs["experiment"])


@pytest.mark.parametrize(
    "module_name",
    [
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "mlxtend",
        "matplotlib",
        "seaborn",
        "pyarrow",
        "yaml",
        "pytest",
        "ruff",
    ],
)
def test_core_dependencies_available(module_name: str) -> None:
    """Verify required core and dev dependencies are importable in .venv."""
    mod = importlib.import_module(module_name)
    assert mod is not None
