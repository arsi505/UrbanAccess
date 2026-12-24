"""Raw dataset, manifest, and input integrity verification for Phase D10."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from urbanaccess.ingestion.archive import is_safe_archive_path
from urbanaccess.ingestion.hashing import sha256_file

EXPECTED_RAW_FILES = {
    "access.zip": {
        "sha256": "A63ED1170696AFEA453EE05A86D099D72B314633752AE85F90B4D22084B8542C",
        "size_bytes": 345789829,
    },
    "access_metrics.csv": {
        "sha256": "92129FB81326D9B05E88693187F2E6D27CDBD7FC46157CD31EF32E25EF1FAFC6",
        "size_bytes": 29991,
    },
}


def verify_raw_datasets(raw_dir: Path) -> pd.DataFrame:
    """Verify raw dataset hashes, file sizes, archive integrity, and path safety."""
    rows: list[dict[str, Any]] = []
    for filename, expected in EXPECTED_RAW_FILES.items():
        path = raw_dir / filename
        exists = path.is_file()
        actual_sha = sha256_file(path).upper() if exists else ""
        actual_size = path.stat().st_size if exists else 0
        archive_ok = True
        unsafe_paths = 0
        member_count = 0

        if exists and filename.endswith(".zip"):
            try:
                with zipfile.ZipFile(path, "r") as zf:
                    bad = zf.testzip()
                    archive_ok = bad is None
                    infos = zf.infolist()
                    member_count = len(infos)
                    unsafe_paths = sum(
                        1 for info in infos if not is_safe_archive_path(info.filename)
                    )
            except Exception:
                archive_ok = False

        status = (
            "PASS"
            if (
                exists
                and actual_sha == expected["sha256"]
                and actual_size == expected["size_bytes"]
                and archive_ok
                and unsafe_paths == 0
            )
            else "FAIL"
        )
        rows.append(
            {
                "artifact": filename,
                "exists": exists,
                "expected_sha256": expected["sha256"],
                "actual_sha256": actual_sha,
                "sha256_match": actual_sha == expected["sha256"],
                "expected_size_bytes": expected["size_bytes"],
                "actual_size_bytes": actual_size,
                "size_match": actual_size == expected["size_bytes"],
                "archive_integrity_ok": archive_ok,
                "unsafe_archive_paths": unsafe_paths,
                "archive_member_count": member_count,
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def verify_frozen_manifests(root: Path) -> dict[str, Any]:
    """Verify SHA-256 hashes recorded in all frozen D01-D09 output manifests."""
    manifests_dir = root / "data" / "manifests"
    checked = 0
    mismatches: list[dict[str, str]] = []
    manifest_files = sorted(manifests_dir.glob("d0*_output_manifest.json"))
    raw_manifest = manifests_dir / "raw_data_manifest.json"
    if raw_manifest.is_file():
        manifest_files.insert(0, raw_manifest)

    for mf in manifest_files:
        payload = json.loads(mf.read_text(encoding="utf-8"))
        # Support multiple manifest schemas used across D01-D09
        entries: list[tuple[str, str]] = []
        if "artifacts" in payload and isinstance(payload["artifacts"], list):
            for item in payload["artifacts"]:
                if isinstance(item, dict) and "path" in item and "sha256" in item:
                    entries.append((item["path"], item["sha256"]))
        elif "outputs" in payload and isinstance(payload["outputs"], dict):
            for rel, meta in payload["outputs"].items():
                if isinstance(meta, dict) and "sha256" in meta:
                    entries.append((rel, meta["sha256"]))
                elif isinstance(meta, str):
                    entries.append((rel, meta))
        elif "files" in payload and isinstance(payload["files"], dict):
            for rel, meta in payload["files"].items():
                if isinstance(meta, dict) and "sha256" in meta:
                    entries.append((meta.get("path", rel), meta["sha256"]))

        for rel_path, expected_sha in entries:
            target = root / rel_path
            checked += 1
            if not target.is_file():
                mismatches.append(
                    {"manifest": mf.name, "path": rel_path, "reason": "missing"}
                )
                continue
            actual_sha = sha256_file(target).upper()
            if actual_sha != expected_sha.upper():
                mismatches.append(
                    {
                        "manifest": mf.name,
                        "path": rel_path,
                        "reason": f"sha256_mismatch:{actual_sha[:12]}!={expected_sha[:12]}",
                    }
                )

    return {
        "manifests_inspected": [m.name for m in manifest_files],
        "artifacts_checked": checked,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "all_verified": len(mismatches) == 0 and checked > 0,
    }
