"""Automated tests for Phase D09 publication-quality visualization and academic tables."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from urbanaccess.paths import get_project_paths
from urbanaccess.visualization.captions import FIGURE_CAPTIONS
from urbanaccess.visualization.data_sources import sha256_file
from urbanaccess.visualization.style import METHOD_ORDER, apply_academic_style
from urbanaccess.visualization.validation import verify_frozen_inputs


def test_frozen_inputs_and_d08_source_change_parity() -> None:
    """Verify frozen D01-D08 inputs and D08 baseline source-change parity audit."""
    paths = get_project_paths()
    res = verify_frozen_inputs(paths)
    assert res["all_frozen_inputs_valid"] is True
    assert res["canonical_sha256_matches"] is True

    audit_path = paths.results_audits / "d09_source_change_verification.json"
    assert audit_path.is_file()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["exact_parity_verified"] is True
    assert audit["selection_mismatches"] == 0
    assert audit["numerator_mismatches"] == 0
    assert audit["denominator_mismatches"] == 0
    assert audit["eval_coverage_max_abs_diff"] <= 1e-12


def test_all_17_figures_exported_and_manifest_complete() -> None:
    """Verify PNG/SVG/PDF exports, captions, and figure_manifest.json completeness."""
    paths = get_project_paths()
    manifest_path = paths.results_figures / "figure_manifest.json"
    assert manifest_path.is_file()
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(entries) == 17
    ids = [e["figure_id"] for e in entries]
    assert ids == [f"F{i:02d}" for i in range(1, 18)]

    for entry in entries:
        fid = entry["figure_id"]
        assert fid in FIGURE_CAPTIONS
        assert len(entry["caption"]) > 30
        outs = entry["outputs"]
        for fmt in ("png", "svg", "pdf"):
            p = Path(outs[fmt])
            assert p.is_file(), f"Missing {fmt} for {fid}"
            assert p.stat().st_size > 0
            assert sha256_file(p) == outs[f"{fmt}_sha256"]
        if entry["source_data_path"]:
            sp = Path(entry["source_data_path"])
            assert sp.is_file()
            assert sha256_file(sp) == entry["source_data_hash"]


def test_plot_source_data_numerical_consistency() -> None:
    """Verify F06, F08, F09, F13, F15 plot data match frozen D08 statistics exactly."""
    paths = get_project_paths()
    sd_dir = paths.results_figures / "source_data"

    # F06: City-macro & Geo-group-macro estimands kept distinct
    f06 = pd.read_csv(sd_dir / "F06_primary_seven_method_benchmark.csv")
    assert set(f06["estimand"].unique()) == {"City-Macro (N=49)", "Geo-Group-Macro (N=47)"}
    c_m01 = f06[(f06["estimand"] == "City-Macro (N=49)") & (f06["method_id"] == "M01_pamps_mean")]
    c_b02 = f06[
        (f06["estimand"] == "City-Macro (N=49)") & (f06["method_id"] == "B02_support_ranking")
    ]
    assert abs(float(c_m01["mean"].iloc[0]) - 0.3827122541982057) < 1e-12
    assert abs(float(c_b02["mean"].iloc[0]) - 0.33640002512681677) < 1e-12

    # F08: All 49 cities present and 5 negative cities preserved (including Buffalo)
    f08 = pd.read_csv(sd_dir / "F08_city_paired_differences_m01_vs_b02.csv")
    assert len(f08) == 49
    neg = f08[f08["diff_pp"] < 0]
    assert len(neg) == 5
    assert "buffalo" in set(neg["city_id"])
    buf_diff = float(neg[neg["city_id"] == "buffalo"]["diff_pp"].iloc[0])
    assert buf_diff < 0.0

    # F09: Conditional group-block bootstrap intervals in pp
    f09 = pd.read_csv(sd_dir / "F09_group_effect_sizes_forest.csv")
    row_w = f09[(f09["comparison"] == "M01_vs_B02") & (f09["metric"] == "worst_coverage")].iloc[0]
    assert int(row_w["n_blocks"]) == 47
    assert abs(float(row_w["mean_diff_pp"]) - 4.621581030096906) < 1e-9
    assert float(row_w["ci_lower_pp"]) < float(row_w["mean_diff_pp"]) < float(row_w["ci_upper_pp"])

    # F13: Infeasible len=4, k=2 preserved as NaN, not 0
    f13 = pd.read_csv(sd_dir / "F13_pattern_length_budget_grid.csv")
    infeas = f13[(f13["pattern_length"] == 4) & (f13["budget_k"] == 2)].iloc[0]
    assert infeas["status"] == "infeasible"
    assert pd.isna(infeas["m01_worst_coverage"])

    # F15: 893 feasible agreements, 188 disagreements, 47 infeasible across 1,128 pairs
    f15 = pd.read_csv(sd_dir / "F15_mean_vs_worst_agreement.csv")
    assert int(f15["feasible_agree_count"].sum()) == 893
    assert int(f15["feasible_disagree_count"].sum()) == 188
    assert int(f15["is_infeasible_config"].sum()) == 1


def test_academic_tables_and_style_invariants() -> None:
    """Verify all 12 academic tables (CSV, Markdown, LaTeX) and style constants."""
    apply_academic_style()
    assert len(METHOD_ORDER) == 7

    paths = get_project_paths()
    t_manifest_path = paths.results_tables / "table_manifest.json"
    assert t_manifest_path.is_file()
    tables = json.loads(t_manifest_path.read_text(encoding="utf-8"))
    assert len(tables) == 12
    assert [t["table_id"] for t in tables] == [f"T{i:02d}" for i in range(1, 13)]
    for t in tables:
        assert Path(t["csv_path"]).is_file()
        assert Path(t["markdown_path"]).is_file()
        assert Path(t["latex_path"]).is_file()
        assert sha256_file(Path(t["csv_path"])) == t["csv_sha256"]
