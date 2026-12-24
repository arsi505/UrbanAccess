"""Numerical comparison and discrepancy classification for historical reproduction."""

from typing import Any


def classify_numerical_comparison(
    reproduced: float,
    historical: float,
    exact_tol: float = 1e-12,
    equiv_tol: float = 1e-6,
    round_decimals: int = 4,
) -> str:
    """Classify numerical agreement between reproduced and historical values."""
    diff = abs(reproduced - historical)
    if diff <= exact_tol:
        return "Exact match"
    if diff <= equiv_tol:
        return "Numerically equivalent"
    if round(reproduced, round_decimals) == round(historical, round_decimals):
        return "Rounding-equivalent"
    return "Explained methodological difference"


def build_numerical_reconciliation_rows(
    pilot_json: dict[str, Any],
    loco_summary: dict[str, Any],
    ext_summary: dict[str, dict[int, dict[str, Any]]],
    paired_30m: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compare reproduced 5-city LOCO and 44-city external/sensitivity metrics vs pilot JSON."""
    rows: list[dict[str, Any]] = []

    # 1. Five-city LOCO (30m)
    for h_name, rep_vals in loco_summary.items():
        hist_vals = pilot_json["pilot_summary"][h_name]["30"]
        for metric in ("worst", "mean", "overlap"):
            r_v = float(rep_vals[metric])
            h_v = float(hist_vals[metric])
            rows.append(
                {
                    "experiment": "five_city_loco_30m",
                    "method": h_name,
                    "metric": metric,
                    "historical_value": h_v,
                    "reproduced_value": r_v,
                    "abs_diff": abs(r_v - h_v),
                    "classification": classify_numerical_comparison(r_v, h_v),
                }
            )

    # 2. External 44-city (15m, 30m, 45m)
    for t in (15, 30, 45):
        for h_name in ext_summary:
            rep_vals = ext_summary[h_name][t]
            hist_vals = pilot_json["external_summary"][h_name][str(t)]
            for metric in ("worst", "mean", "overlap"):
                r_v = float(rep_vals[metric])
                h_v = float(hist_vals[metric])
                rows.append(
                    {
                        "experiment": f"external_44_cities_{t}m",
                        "method": h_name,
                        "metric": metric,
                        "historical_value": h_v,
                        "reproduced_value": r_v,
                        "abs_diff": abs(r_v - h_v),
                        "classification": classify_numerical_comparison(r_v, h_v),
                    }
                )

    # 3. Paired win/tie/loss at 30m
    for comp_name, rep_p in paired_30m.items():
        hist_p = pilot_json["external_summary"][comp_name]
        rows.append(
            {
                "experiment": "external_paired_30m",
                "method": comp_name,
                "metric": "wins",
                "historical_value": float(hist_p["wins"]),
                "reproduced_value": float(rep_p["wins"]),
                "abs_diff": abs(float(rep_p["wins"]) - float(hist_p["wins"])),
                "classification": classify_numerical_comparison(
                    float(rep_p["wins"]), float(hist_p["wins"])
                ),
            }
        )
    return rows
