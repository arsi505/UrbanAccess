"""UrbanAccess: Population-Aware Multi-Scenario Frequent Pattern Selection."""

__version__ = "0.1.0"

from urbanaccess.config import load_all_configs, load_yaml_config
from urbanaccess.paths import get_project_paths, get_repo_root

__all__ = [
    "__version__",
    "get_project_paths",
    "get_repo_root",
    "load_all_configs",
    "load_yaml_config",
]
