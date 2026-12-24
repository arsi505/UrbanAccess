"""Execute UrbanAccess Phase D02 data preprocessing and scenario construction."""

from urbanaccess.preprocessing import run_d02_pipeline


def main() -> None:
    """CLI entry point for Phase D02 preprocessing."""
    run_d02_pipeline()


if __name__ == "__main__":
    main()
