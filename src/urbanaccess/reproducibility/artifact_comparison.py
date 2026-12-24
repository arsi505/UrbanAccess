"""D08 statistical reconciliation, agreement correction, and D09 figure/table verification."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from urbanaccess.reproducibility.canonical_comparison import NumericalPolicy, compare_series_values


def reconcile_d08_statistics(
    orig_stats_dir: Path,
    iso_stats_dir: Path,
    policy: NumericalPolicy = NumericalPolicy(),
) -> pd.DataFrame:
    """Reconcile all D08 statistical CSV and JSON outputs."""
    rows: list[dict[str, Any]] = []
    for orig_file in sorted(orig_stats_dir.glob("d08_*")):
        iso_file = iso_stats_dir / orig_file.name
        if not iso_file.is_file():
            rows.append(
                {
                    "artifact": orig_file.name,
                    "orig_rows": 0,
                    "iso_rows": 0,
                    "mismatches": 1,
                    "max_abs_diff": float("inf"),
                    "status": "FAIL",
                }
            )
            continue

        if orig_file.suffix == ".json":
            o_obj = json.loads(orig_file.read_text("utf-8"))
            i_obj = json.loads(iso_file.read_text("utf-8"))
            ok = o_obj == i_obj
            rows.append(
                {
                    "artifact": orig_file.name,
                    "orig_rows": len(o_obj) if isinstance(o_obj, list) else 1,
                    "iso_rows": len(i_obj) if isinstance(i_obj, list) else 1,
                    "mismatches": 0 if ok else 1,
                    "max_abs_diff": 0.0 if ok else 1.0,
                    "status": "PASS" if ok else "FAIL",
                }
            )
            continue

        df_o = pd.read_csv(orig_file)
        df_i = pd.read_csv(iso_file)
        mismatches = 0
        max_diff = 0.0
        if len(df_o) != len(df_i) or list(df_o.columns) != list(df_i.columns):
            mismatches = abs(len(df_o) - len(df_i)) + 1
            max_diff = float("inf")
        else:
            for col in df_o.columns:
                col_low = col.lower()
                if any(k in col_low for k in ("runtime", "memory", "alloc", "duration", "time")):
                    continue
                ok, diff, n_mis = compare_series_values(df_o[col], df_i[col], policy)
                if np.isfinite(diff):
                    max_diff = max(max_diff, diff)
                if not ok:
                    mismatches += n_mis

        rows.append(
            {
                "artifact": orig_file.name,
                "orig_rows": len(df_o),
                "iso_rows": len(df_i),
                "mismatches": mismatches,
                "max_abs_diff": max_diff,
                "status": "PASS" if mismatches == 0 else "FAIL",
            }
        )
    return pd.DataFrame(rows)


def compute_corrected_mean_worst_agreement(
    training_selection_parquet: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute M01 vs M02 selection agreement excluding jointly infeasible folds."""
    df = pd.read_parquet(training_selection_parquet)
    m01 = df[df["method_id"] == "M01_pamps_mean"].copy()
    m02 = df[df["method_id"] == "M02_pamps_worst"].copy()

    merged = m01.merge(
        m02,
        on=["experiment_group", "config_id", "fold_id"],
        suffixes=("_m01", "_m02"),
        how="inner",
    )

    rows: list[dict[str, Any]] = []
    for (exp_grp, cfg_id), grp in merged.groupby(["experiment_group", "config_id"], sort=True):
        n_folds = len(grp)
        feasible_mask = (grp["feasibility_status_m01"] == "feasible") & (
            grp["feasibility_status_m02"] == "feasible"
        )
        infeasible_mask = (grp["feasibility_status_m01"] != "feasible") & (
            grp["feasibility_status_m02"] != "feasible"
        )
        n_feasible = int(feasible_mask.sum())
        n_infeasible = int(infeasible_mask.sum())

        feas_grp = grp[feasible_mask]
        agree_feas = int(
            (feas_grp["selected_patterns_m01"] == feas_grp["selected_patterns_m02"]).sum()
        )
        disagree_feas = n_feasible - agree_feas
        feas_rate = float(agree_feas / n_feasible) if n_feasible > 0 else np.nan

        rows.append(
            {
                "experiment_group": exp_grp,
                "config_id": cfg_id,
                "n_folds": n_folds,
                "n_feasible_folds": n_feasible,
                "feasible_agree_count": agree_feas,
                "feasible_disagree_count": disagree_feas,
                "infeasible_fold_count": n_infeasible,
                "is_infeasible_config": n_feasible == 0,
                "feasible_agreement_rate": feas_rate,
            }
        )

    summary_df = pd.DataFrame(rows)
    totals = {
        "total_comparisons": int(summary_df["n_folds"].sum()),
        "feasible_comparisons": int(summary_df["n_feasible_folds"].sum()),
        "feasible_agreements": int(summary_df["feasible_agree_count"].sum()),
        "feasible_disagreements": int(summary_df["feasible_disagree_count"].sum()),
        "jointly_infeasible": int(summary_df["infeasible_fold_count"].sum()),
        "feasible_agreement_rate": float(
            summary_df["feasible_agree_count"].sum() / summary_df["n_feasible_folds"].sum()
        ),
        "feasible_disagreement_rate": float(
            summary_df["feasible_disagree_count"].sum() / summary_df["n_feasible_folds"].sum()
        ),
    }
    return summary_df, totals


def export_corrected_t09_tables(
    corrected_mw_df: pd.DataFrame,
    tables_dir: Path,
) -> list[Path]:
    """Export separately versioned corrected Table T09 in CSV, Markdown, and LaTeX."""
    csv_dir = tables_dir / "csv"
    md_dir = tables_dir / "markdown"
    tex_dir = tables_dir / "latex"
    csv_dir.mkdir(parents=True, exist_ok=True)
    md_dir.mkdir(parents=True, exist_ok=True)
    tex_dir.mkdir(parents=True, exist_ok=True)

    df_out = corrected_mw_df.copy()
    csv_path = csv_dir / "d10_corrected_T09_mean_worst_agreement.csv"
    md_path = md_dir / "d10_corrected_T09_mean_worst_agreement.md"
    tex_path = tex_dir / "d10_corrected_T09_mean_worst_agreement.tex"

    df_out.to_csv(csv_path, index=False)

    # Markdown
    headers = list(df_out.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, r in df_out.iterrows():
        vals = [
            f"{v:.4f}"
            if isinstance(v, float) and np.isfinite(v)
            else ("N/A (infeasible)" if pd.isna(v) else str(v))
            for v in r.tolist()
        ]
        lines.append("| " + " | ".join(vals) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # LaTeX
    tex_lines = [
        "\\begin{tabular}{llrrrrrrr}",
        "\\toprule",
        "Group & Config & Folds & Feasible & Agree & Disagree & Infeasible & Rate \\\\",
        "\\midrule",
    ]
    for _, r in df_out.iterrows():
        rate_str = (
            f"{r['feasible_agreement_rate']:.4f}"
            if pd.notna(r["feasible_agreement_rate"])
            else "N/A"
        )
        cfg_esc = str(r["config_id"]).replace("_", "\\_")
        grp_esc = str(r["experiment_group"]).replace("_", "\\_")
        tex_lines.append(
            f"{grp_esc} & {cfg_esc} & {int(r['n_folds'])} & {int(r['n_feasible_folds'])} & "
            f"{int(r['feasible_agree_count'])} & {int(r['feasible_disagree_count'])} & "
            f"{int(r['infeasible_fold_count'])} & {rate_str} \\\\"
        )
    tex_lines.extend(["\\bottomrule", "\\end{tabular}"])
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    return [csv_path, md_path, tex_path]


def _normalize_svg(text: str) -> str:
    """Strip volatile SVG metadata/id attributes for deterministic vector comparison."""
    text = re.sub(r"<dc:date>.*?</dc:date>", "<dc:date/>", text, flags=re.DOTALL)
    text = re.sub(r'id="[a-zA-Z0-9_-]+"', 'id="NORM"', text)
    text = re.sub(r'xlink:href="#[a-zA-Z0-9_-]+"', 'xlink:href="#NORM"', text)
    text = re.sub(r'url\(#[-a-zA-Z0-9_]+\)', 'url(#NORM)', text)
    return text


def reconcile_d09_figures_and_tables(
    orig_results_dir: Path,
    iso_results_dir: Path,
    policy: NumericalPolicy = NumericalPolicy(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconcile all 17 figures (including source_data) and 12 tables between D09 runs."""
    orig_fig_list = json.loads(
        (orig_results_dir / "figures" / "figure_manifest.json").read_text("utf-8")
    )
    iso_fig_list = json.loads(
        (iso_results_dir / "figures" / "figure_manifest.json").read_text("utf-8")
    )

    orig_figs = {f["figure_id"]: f for f in orig_fig_list}
    iso_figs = {f["figure_id"]: f for f in iso_fig_list}

    fig_rows: list[dict[str, Any]] = []
    for fig_id in sorted(set(orig_figs) | set(iso_figs)):
        fo = orig_figs.get(fig_id, {})
        fi = iso_figs.get(fig_id, {})
        fo_out = fo.get("outputs", {})
        fi_out = fi.get("outputs", {})
        png_p = Path(fi_out.get("png", "")) if fi_out.get("png") else Path("__missing__")
        svg_p = Path(fi_out.get("svg", "")) if fi_out.get("svg") else Path("__missing__")
        pdf_p = Path(fi_out.get("pdf", "")) if fi_out.get("pdf") else Path("__missing__")
        png_ok = png_p.is_file()
        svg_ok = svg_p.is_file()
        pdf_ok = pdf_p.is_file()

        svg_match = False
        orig_svg_p = Path(fo_out.get("svg", "")) if fo_out.get("svg") else Path("__missing__")
        if svg_ok and orig_svg_p.is_file():
            s_o = _normalize_svg(orig_svg_p.read_text("utf-8"))
            s_i = _normalize_svg(svg_p.read_text("utf-8"))
            svg_match = s_o == s_i

        sd_match = True
        sd_max_diff = 0.0
        sd_rel = fi.get("source_data_path")
        if sd_rel:
            op_sd = Path(fo.get("source_data_path", ""))
            ip_sd = Path(sd_rel)
            if op_sd.is_file() and ip_sd.is_file():
                df_o = pd.read_csv(op_sd)
                df_i = pd.read_csv(ip_sd)
                if len(df_o) != len(df_i) or list(df_o.columns) != list(df_i.columns):
                    sd_match = False
                    sd_max_diff = float("inf")
                else:
                    for col in df_o.columns:
                        col_low = col.lower()
                        if any(k in col_low for k in ("runtime", "memory", "alloc", "duration")):
                            continue
                        ok, diff, _ = compare_series_values(df_o[col], df_i[col], policy)
                        if np.isfinite(diff):
                            sd_max_diff = max(sd_max_diff, diff)
                        if not ok:
                            sd_match = False
            else:
                sd_match = False

        cap_match = fo.get("caption", "") == fi.get("caption", "")
        fig_rows.append(
            {
                "figure_id": fig_id,
                "png_exists": png_ok,
                "svg_exists": svg_ok,
                "pdf_exists": pdf_ok,
                "normalized_svg_match": svg_match,
                "source_data_match": sd_match,
                "source_data_max_abs_diff": sd_max_diff,
                "caption_match": cap_match,
                "status": "PASS"
                if (png_ok and svg_ok and pdf_ok and sd_match and cap_match)
                else "FAIL",
            }
        )

    # Tables
    orig_tbl_list = json.loads(
        (orig_results_dir / "tables" / "table_manifest.json").read_text("utf-8")
    )
    iso_tbl_list = json.loads(
        (iso_results_dir / "tables" / "table_manifest.json").read_text("utf-8")
    )
    orig_tbls = {t["table_id"]: t for t in orig_tbl_list}
    iso_tbls = {t["table_id"]: t for t in iso_tbl_list}

    tbl_rows: list[dict[str, Any]] = []
    for tbl_id in sorted(set(orig_tbls) | set(iso_tbls)):
        to = orig_tbls.get(tbl_id, {})
        ti = iso_tbls.get(tbl_id, {})
        op_csv = Path(to.get("csv_path", ""))
        ip_csv = Path(ti.get("csv_path", ""))
        csv_match = False
        max_diff = 0.0
        if op_csv.is_file() and ip_csv.is_file():
            df_o = pd.read_csv(op_csv)
            df_i = pd.read_csv(ip_csv)
            if len(df_o) == len(df_i) and list(df_o.columns) == list(df_i.columns):
                csv_match = True
                for col in df_o.columns:
                    col_low = col.lower()
                    if any(k in col_low for k in ("runtime", "memory", "alloc", "duration")):
                        continue
                    ok, diff, _ = compare_series_values(df_o[col], df_i[col], policy)
                    if np.isfinite(diff):
                        max_diff = max(max_diff, diff)
                    if not ok:
                        csv_match = False
        md_ok = Path(ti.get("markdown_path", "")).is_file()
        tex_ok = Path(ti.get("latex_path", "")).is_file()
        tbl_rows.append(
            {
                "table_id": tbl_id,
                "csv_match": csv_match,
                "markdown_exists": md_ok,
                "latex_exists": tex_ok,
                "max_abs_diff": max_diff,
                "status": "PASS" if (csv_match and md_ok and tex_ok) else "FAIL",
            }
        )

    return pd.DataFrame(fig_rows), pd.DataFrame(tbl_rows)
