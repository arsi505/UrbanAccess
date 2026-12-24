"""City eligibility cohort selection from D01 manifest."""

from pathlib import Path

import pandas as pd


def load_eligible_city_cohort(eligibility_csv: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Return sorted primary-eligible cities and excluded city records."""
    if not eligibility_csv.is_file():
        raise FileNotFoundError(f"D01 eligibility manifest not found: {eligibility_csv}")

    df = pd.read_csv(eligibility_csv, dtype={"city_id": str})
    eligible: list[str] = []
    excluded: list[dict[str, str]] = []

    for _, row in df.sort_values("city_id").iterrows():
        city_id = str(row["city_id"])
        is_elig = bool(row["eligible_primary_30min"])
        if is_elig:
            eligible.append(city_id)
        else:
            excluded.append(
                {
                    "city_id": city_id,
                    "overall_status": str(row["overall_status"]),
                    "reasons": str(row["reasons"]),
                }
            )
    return eligible, excluded
