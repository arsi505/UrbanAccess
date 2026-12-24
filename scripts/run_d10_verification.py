"""CLI entry point for UrbanAccess Phase D10 reproducibility verification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from urbanaccess.reproducibility import run_d10_verification


def main() -> None:
    """Parse arguments and execute Phase D10 verification."""
    parser = argparse.ArgumentParser(
        description="Run UrbanAccess Phase D10 full reproducibility verification."
    )
    parser.add_argument(
        "--original-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to the original UrbanAccess workspace (read-only reference).",
    )
    parser.add_argument(
        "--isolated-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "UrbanAccess_D10_Verification",
        help="Path to the isolated verification workspace.",
    )
    parser.add_argument(
        "--isolated-python",
        type=Path,
        default=None,
        help="Optional path to the isolated virtual environment python.exe.",
    )
    args = parser.parse_args()

    summary = run_d10_verification(
        original_root=args.original_root,
        isolated_root=args.isolated_root,
        isolated_python=args.isolated_python,
    )
    print(json.dumps(summary, indent=2))
    if summary.get("overall_status") != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
