"""Repository path resolution utilities for UrbanAccess."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    """Canonical directory paths anchored at the repository root."""

    root: Path
    configs: Path
    data_raw: Path
    data_interim: Path
    data_processed: Path
    data_manifests: Path
    results_audits: Path
    results_metrics: Path
    results_tables: Path
    results_figures: Path
    results_logs: Path
    preliminary: Path
    docs: Path
    tests: Path

    @property
    def results_statistics(self) -> Path:
        """Return results/statistics directory path."""
        return self.root / "results" / "statistics"


def get_repo_root(start: Path | None = None) -> Path:
    """Resolve the UrbanAccess repository root by locating pyproject.toml."""
    current = (start or Path(__file__)).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError("Could not locate repository root containing pyproject.toml.")


def get_project_paths(root: Path | None = None) -> ProjectPaths:
    """Return resolved canonical paths for the UrbanAccess repository."""
    repo_root = get_repo_root(root)
    return ProjectPaths(
        root=repo_root,
        configs=repo_root / "configs",
        data_raw=repo_root / "data" / "raw",
        data_interim=repo_root / "data" / "interim",
        data_processed=repo_root / "data" / "processed",
        data_manifests=repo_root / "data" / "manifests",
        results_audits=repo_root / "results" / "audits",
        results_metrics=repo_root / "results" / "metrics",
        results_tables=repo_root / "results" / "tables",
        results_figures=repo_root / "results" / "figures",
        results_logs=repo_root / "results" / "logs",
        preliminary=repo_root / "preliminary",
        docs=repo_root / "docs",
        tests=repo_root / "tests",
    )
