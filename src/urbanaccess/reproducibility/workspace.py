"""Isolated workspace resolution and original artifact preservation for Phase D10."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from urbanaccess.ingestion.hashing import sha256_file
from urbanaccess.paths import ProjectPaths, get_project_paths


@dataclass(frozen=True)
class VerificationWorkspace:
    """Pair of read-only original workspace and isolated verification workspace."""

    original_root: Path
    isolated_root: Path

    @property
    def original_paths(self) -> ProjectPaths:
        """Return ProjectPaths for the original workspace (read-only)."""
        return get_project_paths(self.original_root)

    @property
    def isolated_paths(self) -> ProjectPaths:
        """Return ProjectPaths for the isolated verification workspace."""
        return get_project_paths(self.isolated_root)

    def assert_isolated(self, target_path: Path) -> None:
        """Ensure a write target resides inside the isolated workspace or D10 outputs."""
        resolved = target_path.resolve()
        iso = self.isolated_root.resolve()
        orig = self.original_root.resolve()
        if resolved == orig or (orig in resolved.parents and iso not in resolved.parents):
            # Allow writing only D10-specific artifacts in original_root when explicitly requested
            rel = resolved.relative_to(orig).as_posix()
            allowed_d10 = (
                rel.startswith("data/manifests/d10_")
                or rel.startswith("results/audits/d10_")
                or rel.startswith("results/logs/d10_")
                or rel.startswith("results/statistics/d10_")
                or rel.startswith("results/tables/")
                or rel.startswith("docs/")
            )
            if not allowed_d10:
                raise PermissionError(
                    f"Refusing to overwrite non-D10 original artifact: {resolved}"
                )


def snapshot_directory_hashes(root: Path, subdirs: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """Compute SHA-256 and byte sizes for all non-cache files under given subdirectories."""
    inventory: dict[str, dict[str, Any]] = {}
    for subdir in subdirs:
        base = root / subdir
        if not base.exists():
            continue
        for file_path in sorted(base.rglob("*")):
            if not file_path.is_file():
                continue
            if "__pycache__" in file_path.parts or any(
                p.endswith(".egg-info") for p in file_path.parts
            ):
                continue
            rel = file_path.relative_to(root).as_posix()
            inventory[rel] = {
                "sha256": sha256_file(file_path).upper(),
                "size_bytes": file_path.stat().st_size,
            }
    return inventory


def verify_original_preservation(
    before: dict[str, dict[str, Any]],
    after: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Verify that no frozen original files were modified or deleted."""
    modified: list[str] = []
    missing: list[str] = []
    for rel, meta in before.items():
        if rel not in after:
            missing.append(rel)
        elif after[rel]["sha256"] != meta["sha256"]:
            modified.append(rel)
    return {
        "checked_files": len(before),
        "modified_count": len(modified),
        "missing_count": len(missing),
        "modified_files": modified,
        "missing_files": missing,
        "preserved": len(modified) == 0 and len(missing) == 0,
    }
