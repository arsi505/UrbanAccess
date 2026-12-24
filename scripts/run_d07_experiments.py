"""CLI entry point for UrbanAccess Phase D07 comprehensive experiments."""

import argparse

from urbanaccess.experimentation import run_d07_experiments


def main() -> None:
    """Parse CLI arguments and run Phase D07 experiments."""
    parser = argparse.ArgumentParser(description="Run UrbanAccess Phase D07 experiments.")
    parser.add_argument("--inventory-only", action="store_true", help="Build inventory only.")
    parser.add_argument("--validate-only", action="store_true", help="Validate protocol only.")
    parser.add_argument("--resume", action="store_true", help="Resume from D07 checkpoint.")
    parser.add_argument("--group", type=str, default=None, help="Run a single group (E01-E09).")
    args = parser.parse_args()

    run_d07_experiments(
        inventory_only=args.inventory_only,
        validate_only=args.validate_only,
        resume=args.resume,
        only_group=args.group,
    )


if __name__ == "__main__":
    main()
