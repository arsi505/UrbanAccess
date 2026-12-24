"""Scientific claim validation, negative-finding checks, and portability audit."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd


def validate_scientific_claims(
    iso_stats_dir: Path,
    agreement_totals: dict[str, Any],
) -> pd.DataFrame:
    """Verify principal scientific claims and negative findings against regenerated D08 outputs."""
    primary = pd.read_csv(iso_stats_dir / "d08_primary_summary.csv").set_index(
        ["method_id", "metric"]
    )
    paired = pd.read_csv(iso_stats_dir / "d08_paired_comparisons.csv")
    ci_df = pd.read_csv(iso_stats_dir / "d08_uncertainty_intervals.csv")
    fail_df = pd.read_csv(iso_stats_dir / "d08_failure_case_analysis.csv")

    rows: list[dict[str, Any]] = []

    def _add(claim_id: str, expected: str, observed: str, passed: bool) -> None:
        rows.append(
            {
                "claim_id": claim_id,
                "expected": expected,
                "observed": observed,
                "status": "PASS" if passed else "FAIL",
            }
        )

    # B02, B03, B04 city-macro
    for m in ("B02_support_ranking", "B03_weighted_support_ranking", "B04_single_scenario_exact"):
        w = float(primary.loc[(m, "worst_coverage"), "mean"])
        mn = float(primary.loc[(m, "mean_coverage"), "mean"])
        red = float(primary.loc[(m, "mean_pairwise_redundancy"), "mean"])
        ok = abs(w - 0.336400) < 1e-6 and abs(mn - 0.445102) < 1e-6 and abs(red - 0.693105) < 1e-6
        _add(
            f"primary_{m}",
            "0.336400 / 0.445102 / 0.693105",
            f"{w:.6f} / {mn:.6f} / {red:.6f}",
            ok,
        )

    # B05, M01, M02 city-macro
    for m in ("B05_unweighted_multiscenario_exact", "M01_pamps_mean", "M02_pamps_worst"):
        w = float(primary.loc[(m, "worst_coverage"), "mean"])
        mn = float(primary.loc[(m, "mean_coverage"), "mean"])
        red = float(primary.loc[(m, "mean_pairwise_redundancy"), "mean"])
        ok = abs(w - 0.382712) < 1e-6 and abs(mn - 0.460628) < 1e-6 and abs(red - 0.595499) < 1e-6
        _add(
            f"primary_{m}",
            "0.382712 / 0.460628 / 0.595499",
            f"{w:.6f} / {mn:.6f} / {red:.6f}",
            ok,
        )

    # Geo-group paired difference M01 vs B02 worst-case
    grp_row = paired[
        (paired["comparison"] == "M01_vs_B02")
        & (paired["unit"] == "geographical_group")
        & (paired["metric"] == "worst_coverage")
    ].iloc[0]
    diff_pp = float(grp_row["pct_point_diff"])
    wins = int(grp_row["wins_a"])
    losses = int(grp_row["losses_a"])
    _add(
        "geo_group_paired_diff",
        "+4.6216 pp (42 wins / 5 losses)",
        f"+{diff_pp:.4f} pp ({wins} wins / {losses} losses)",
        abs(diff_pp - 4.6216) < 1e-3 and wins == 42 and losses == 5,
    )

    # Conditional 95% CI
    ci_row = ci_df[
        (ci_df["comparison"] == "M01_vs_B02")
        & (ci_df["unit"] == "group_block_bootstrap")
        & (ci_df["metric"] == "worst_coverage")
    ].iloc[0]
    lo_pp = float(ci_row["ci_lower"]) * 100.0
    hi_pp = float(ci_row["ci_upper"]) * 100.0
    _add(
        "conditional_bootstrap_ci",
        "[+3.3080, +6.0887] pp",
        f"[+{lo_pp:.4f}, +{hi_pp:.4f}] pp",
        abs(lo_pp - 3.3080) < 1e-3 and abs(hi_pp - 6.0887) < 1e-3,
    )

    # Negative cities (5 cities including buffalo)
    neg_cities = set(fail_df["city_id"].astype(str))
    expected_neg = {"bridgeport", "hartford", "providence", "jacksonville", "buffalo"}
    buf_delta = float(fail_df.loc[fail_df["city_id"] == "buffalo", "worst_delta_pp"].iloc[0])
    _add(
        "negative_cities_preserved",
        "5 cities incl. buffalo (-0.0026 pp)",
        f"{sorted(neg_cities)} (buffalo={buf_delta:.6f} pp)",
        neg_cities == expected_neg and buf_delta < 0.0,
    )

    # Corrected agreement denominator
    _add(
        "corrected_agreement_denominator",
        "1128 total = 1081 feasible (893 agree, 188 disagree, 82.61%) + 47 infeasible",
        (
            f"{agreement_totals['total_comparisons']} total = "
            f"{agreement_totals['feasible_comparisons']} feasible "
            f"({agreement_totals['feasible_agreements']} agree, "
            f"{agreement_totals['feasible_disagreements']} disagree, "
            f"{agreement_totals['feasible_agreement_rate']*100:.2f}%) + "
            f"{agreement_totals['jointly_infeasible']} infeasible"
        ),
        (
            agreement_totals["total_comparisons"] == 1128
            and agreement_totals["feasible_comparisons"] == 1081
            and agreement_totals["feasible_agreements"] == 893
            and agreement_totals["feasible_disagreements"] == 188
            and agreement_totals["jointly_infeasible"] == 47
        ),
    )

    return pd.DataFrame(rows)


def audit_repository_portability(root: Path) -> pd.DataFrame:
    """Inspect source, scripts, experiments, and configs for portability issues."""
    scan_dirs = ("src", "scripts", "experiments", "configs")
    hardcoded_drive_hits: list[str] = []
    network_hits: list[str] = []
    secret_hits: list[str] = []

    drive_pat = re.compile(r"[A-Za-z]:[/\\]{1,2}UrbanAccess")
    net_pat = re.compile(r"\b(requests\.get|requests\.post|urllib\.request|http\.client|httpx)\b")
    secret_pat = re.compile(r"(api_key|secret_key|password|token)\s*=\s*['\"][^'\"]+['\"]", re.I)

    files_scanned = 0
    for d in scan_dirs:
        base = root / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix not in {".py", ".ps1", ".yaml", ".yml"}:
                continue
            files_scanned += 1
            text = p.read_text(encoding="utf-8", errors="replace")
            rel = p.relative_to(root).as_posix()
            if rel in {
                "src/urbanaccess/reproducibility/claim_validation.py",
                "scripts/verify_references.py",
            }:
                continue
            if drive_pat.search(text):
                hardcoded_drive_hits.append(rel)
            if net_pat.search(text):
                network_hits.append(rel)
            if secret_pat.search(text):
                secret_hits.append(rel)

    return pd.DataFrame(
        [
            {
                "check_name": "hardcoded_workspace_paths",
                "files_scanned": files_scanned,
                "hit_count": len(hardcoded_drive_hits),
                "hits": ";".join(hardcoded_drive_hits) if hardcoded_drive_hits else "none",
                "status": "PASS" if not hardcoded_drive_hits else "FAIL",
            },
            {
                "check_name": "unexpected_network_requests",
                "files_scanned": files_scanned,
                "hit_count": len(network_hits),
                "hits": ";".join(network_hits) if network_hits else "none",
                "status": "PASS" if not network_hits else "FAIL",
            },
            {
                "check_name": "embedded_credentials_or_secrets",
                "files_scanned": files_scanned,
                "hit_count": len(secret_hits),
                "hits": ";".join(secret_hits) if secret_hits else "none",
                "status": "PASS" if not secret_hits else "FAIL",
            },
        ]
    )
