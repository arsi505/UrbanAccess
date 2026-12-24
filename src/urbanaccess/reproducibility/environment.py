"""Clean Python environment and dependency verification for Phase D10."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

CORE_IMPORTS = (
    "urbanaccess",
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "mlxtend",
    "matplotlib",
    "seaborn",
    "pyarrow",
    "yaml",
)

OPTIONAL_IMPORTS = ("geopandas", "shapely")
DEV_IMPORTS = ("pytest", "ruff")


def parse_lock_file(lock_path: Path) -> dict[str, str]:
    """Parse a pinned requirements.lock file into {lowercase_name: version}."""
    locked: dict[str, str] = {}
    if not lock_path.is_file():
        return locked
    for raw_line in lock_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "==" not in line:
            continue
        name, version = line.split("==", 1)
        locked[name.strip().lower()] = version.strip()
    return locked


def _run_pip_json(python_exe: Path, args: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(
        [str(python_exe), "-m", "pip", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def verify_python_environment(
    python_exe: Path | None = None,
    lock_path: Path | None = None,
) -> dict[str, Any]:
    """Verify Python version, imports, pip check, and lock-file parity."""
    exe = python_exe or Path(sys.executable)

    # Query version & packages from the target interpreter
    info_code = (
        "import importlib, json, os, platform, sys; "
        f"mods = {list(CORE_IMPORTS + OPTIONAL_IMPORTS + DEV_IMPORTS)!r}; "
        "avail = {}; "
        "exec('for m in mods:\\n try:\\n  importlib.import_module(m); avail[m]=True\\n"
        " except Exception:\\n  avail[m]=False'); "
        "print(json.dumps({'python_version': platform.python_version(), "
        "'executable': sys.executable, 'base_prefix': sys.base_prefix, "
        "'platform': platform.platform(), 'machine': platform.machine(), "
        "'processor': platform.processor(), 'cpu_count': os.cpu_count(), "
        "'imports': avail}))"
    )
    info_proc = subprocess.run(
        [str(exe), "-c", info_code],
        capture_output=True,
        text=True,
        check=True,
    )
    env_info = json.loads(info_proc.stdout)

    rc_check, out_check, err_check = _run_pip_json(exe, ["check"])
    rc_list, out_list, _ = _run_pip_json(exe, ["list", "--format=json"])
    installed_list = json.loads(out_list) if rc_list == 0 else []
    installed_map = {pkg["name"].lower(): pkg["version"] for pkg in installed_list}

    lock_mismatches: list[dict[str, str]] = []
    locked = parse_lock_file(lock_path) if lock_path else {}
    for pkg_name, expected_ver in locked.items():
        actual_ver = installed_map.get(pkg_name)
        if actual_ver != expected_ver:
            lock_mismatches.append(
                {
                    "package": pkg_name,
                    "expected": expected_ver,
                    "actual": actual_ver or "MISSING",
                }
            )

    core_ok = all(env_info["imports"].get(m, False) for m in CORE_IMPORTS)
    dev_ok = all(env_info["imports"].get(m, False) for m in DEV_IMPORTS)

    return {
        "python_version": env_info["python_version"],
        "executable": env_info["executable"],
        "base_prefix": env_info["base_prefix"],
        "platform": env_info["platform"],
        "machine": env_info["machine"],
        "processor": env_info["processor"],
        "cpu_count": env_info["cpu_count"],
        "pip_check_exit_code": rc_check,
        "pip_check_output": (out_check + err_check).strip(),
        "core_imports_ok": core_ok,
        "dev_imports_ok": dev_ok,
        "optional_imports": {m: env_info["imports"].get(m, False) for m in OPTIONAL_IMPORTS},
        "installed_package_count": len(installed_list),
        "installed_packages": installed_list,
        "lock_file_checked": str(lock_path) if lock_path else None,
        "lock_mismatches": lock_mismatches,
        "exact_lock_parity": len(lock_mismatches) == 0,
        "environment_ok": core_ok and dev_ok and rc_check == 0 and len(lock_mismatches) == 0,
    }


def check_current_imports() -> dict[str, bool]:
    """Check core and optional imports in the current Python process."""
    results: dict[str, bool] = {}
    for mod in CORE_IMPORTS + OPTIONAL_IMPORTS + DEV_IMPORTS:
        try:
            importlib.import_module(mod)
            results[mod] = True
        except Exception:
            results[mod] = False
    return results


def get_git_revision(root: Path) -> dict[str, Any]:
    """Capture Git branch, commit (if any), and status summary."""
    branch_proc = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    commit_proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    status_proc = subprocess.run(
        ["git", "status", "--short"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "branch": branch_proc.stdout.strip() if branch_proc.returncode == 0 else "unavailable",
        "commit": (
            commit_proc.stdout.strip()
            if commit_proc.returncode == 0
            else "uncommitted_no_head"
        ),
        "has_commits": commit_proc.returncode == 0,
        "status_line_count": len(
            [ln for ln in status_proc.stdout.splitlines() if ln.strip()]
        )
        if status_proc.returncode == 0
        else -1,
        "env_os": os.name,
    }
