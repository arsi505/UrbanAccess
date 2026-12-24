"""F10-F13 and F15 sensitivity and mean-vs-worst agreement visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from urbanaccess.paths import ProjectPaths
from urbanaccess.visualization.data_sources import save_source_data
from urbanaccess.visualization.style import DOUBLE_COL_IN, PALETTE, save_figure_variants


def generate_f10_transport_mode_sensitivity(
    paths: ProjectPaths,
    figures_dir: Path,
) -> dict[str, Any]:
    """Generate transportation-mode sensitivity plot (E05) (F10)."""
    df = pd.read_csv(paths.results_metrics / "d07_e05_transport_sensitivity.csv")
    sub = df[df["metric"] == "worst_coverage"].copy()
    sd_path, sd_hash = save_source_data(sub, figures_dir, "F10_transport_mode_sensitivity.csv")

    reselect_configs = [
        ("E05_walk_only", "Walk\nOnly"),
        ("E05_cycle_only", "Cycle\nOnly"),
        ("E05_drive_only", "Drive\nOnly"),
        ("E05_walk_cycle", "Walk +\nCycle"),
        ("E05_walk_drive", "Walk +\nDrive"),
        ("E05_cycle_drive", "Cycle +\nDrive"),
    ]
    transfer_configs = [
        ("E05_transfer_walk", "Walk\n(Transfer)"),
        ("E05_transfer_cycle", "Cycle\n(Transfer)"),
        ("E05_transfer_drive", "Drive\n(Transfer)"),
    ]

    fig, (ax_r, ax_t) = plt.subplots(
        1,
        2,
        figsize=(DOUBLE_COL_IN, 3.0),
        sharey=True,
        gridspec_kw={"width_ratios": [1.8, 1.0]},
    )

    # Panel A: Training-time reselection
    x_r = np.arange(len(reselect_configs))
    w = 0.34
    r_df = sub[sub["procedure"] == "reselection"]
    m01_r = [
        float(
            r_df[(r_df["config_id"] == c) & (r_df["method_id"] == "M01_pamps_mean")]["mean"].iloc[0]
        )
        for c, _ in reselect_configs
    ]
    b02_r = [
        float(
            r_df[(r_df["config_id"] == c) & (r_df["method_id"] == "B02_support_ranking")][
                "mean"
            ].iloc[0]
        )
        for c, _ in reselect_configs
    ]
    ax_r.bar(
        x_r - w / 2,
        b02_r,
        width=w,
        color=PALETTE["sky"],
        edgecolor="#1A1A1A",
        linewidth=0.5,
        label="B02 Support",
    )
    ax_r.bar(
        x_r + w / 2,
        m01_r,
        width=w,
        color=PALETTE["blue"],
        edgecolor="#1A1A1A",
        linewidth=0.5,
        label="M01 PAMPS-Mean (=M02)",
    )
    ax_r.set_xticks(x_r)
    ax_r.set_xticklabels([lbl for _, lbl in reselect_configs], fontsize=6.4)
    ax_r.set_title("A. Training-Time Reselection")
    ax_r.set_ylabel("Worst-Case Coverage (City Mean, N=49)")
    ax_r.set_ylim(0, 0.72)
    ax_r.legend(loc="upper left", fontsize=6.3)

    # Panel B: Fixed-pattern transfer (M01 primary patterns evaluated on single modes)
    x_t = np.arange(len(transfer_configs))
    t_df = sub[sub["procedure"] == "transfer"]
    m01_t = [
        float(
            t_df[(t_df["config_id"] == c) & (t_df["method_id"] == "M01_pamps_mean")]["mean"].iloc[0]
        )
        for c, _ in transfer_configs
    ]
    bars_t = ax_t.bar(
        x_t,
        m01_t,
        width=0.5,
        color=PALETTE["teal"],
        edgecolor="#1A1A1A",
        linewidth=0.5,
        label="M01 Primary Fixed-Pattern Transfer",
    )
    for b in bars_t:
        ax_t.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.012,
            f"{b.get_height():.3f}",
            ha="center",
            va="bottom",
            fontsize=6.2,
        )
    ax_t.set_xticks(x_t)
    ax_t.set_xticklabels([lbl for _, lbl in transfer_configs], fontsize=6.4)
    ax_t.set_title("B. Fixed-Pattern Transfer (M01)")
    ax_t.legend(loc="upper left", fontsize=6.0)
    fig.suptitle(
        "Transportation-Mode Sensitivity (E05, 30 min, P35): Reselection vs Transfer",
        fontsize=8.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    meta = save_figure_variants(fig, figures_dir, "F10_transport_mode_sensitivity")
    return {
        "fig_id": "F10",
        "outputs": meta,
        "source_data_path": str(sd_path),
        "source_data_hash": sd_hash,
    }


def generate_f11_travel_time_sensitivity(
    paths: ProjectPaths,
    figures_dir: Path,
) -> dict[str, Any]:
    """Generate travel-time sensitivity curves at 15, 30, 45, 60, 90 min (E06) (F11)."""
    tt = pd.read_csv(paths.results_statistics / "d08_travel_time_analysis.csv")
    prim = pd.read_csv(paths.results_statistics / "d08_primary_summary.csv")
    prim_w = prim[prim["metric"] == "worst_coverage"]

    # Build clean 15, 30, 45, 60, 90 table
    times = [15, 30, 45, 60, 90]
    rows = []
    for proc in ("reselection", "transfer"):
        for m in ("M01_pamps_mean", "B02_support_ranking", "B04_single_scenario_exact"):
            for t in times:
                if t == 30:
                    val = float(prim_w[prim_w["method_id"] == m]["mean"].iloc[0])
                else:
                    cid = f"E06_{'reselect' if proc == 'reselection' else 'transfer'}_{t}m_p35"
                    val = float(
                        tt[(tt["config_id"] == cid) & (tt["method_id"] == m)]["mean"].iloc[0]
                    )
                rows.append(
                    {
                        "procedure": proc,
                        "method_id": m,
                        "travel_time_min": t,
                        "mean_worst_coverage": val,
                    }
                )
    plot_df = pd.DataFrame(rows)
    sd_path, sd_hash = save_source_data(plot_df, figures_dir, "F11_travel_time_sensitivity.csv")

    fig, (ax_r, ax_t) = plt.subplots(1, 2, figsize=(DOUBLE_COL_IN, 2.95), sharey=True)
    styles = {
        "M01_pamps_mean": ("M01 PAMPS-Mean (=M02)", PALETTE["blue"], "o", "-"),
        "B04_single_scenario_exact": ("B04 Single-Scenario", PALETTE["purple"], "D", "--"),
        "B02_support_ranking": ("B02 Support", PALETTE["sky"], "s", ":"),
    }
    for ax, proc, title in [
        (ax_r, "reselection", "A. Pattern Reselection"),
        (ax_t, "transfer", "B. Fixed-Pattern Transfer (from 30m)"),
    ]:
        p_df = plot_df[plot_df["procedure"] == proc]
        for m, (lbl, c, mk, ls) in styles.items():
            sub = p_df[p_df["method_id"] == m].sort_values("travel_time_min")
            ax.plot(
                sub["travel_time_min"],
                sub["mean_worst_coverage"] * 100.0,
                color=c,
                marker=mk,
                linestyle=ls,
                linewidth=1.35,
                markersize=4.5,
                label=lbl,
            )
        ax.set_xticks(times)
        ax.set_xlabel("Travel-Time Threshold (minutes)")
        ax.set_title(title)
        ax.set_ylim(25, 45)
    ax_r.set_ylabel("Worst-Case Population Coverage (%)")
    ax_r.legend(loc="lower left", fontsize=6.3)
    fig.suptitle(
        "Travel-Time Sensitivity (E06, P35, len=2, k=2): Reselection vs Transfer",
        fontsize=8.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    meta = save_figure_variants(fig, figures_dir, "F11_travel_time_sensitivity")
    return {
        "fig_id": "F11",
        "outputs": meta,
        "source_data_path": str(sd_path),
        "source_data_hash": sd_hash,
    }


def generate_f12_percentile_and_ties_sensitivity(
    paths: ProjectPaths,
    figures_dir: Path,
) -> dict[str, Any]:
    """Generate deficiency-percentile & boundary-tie sensitivity figure (E07) (F12)."""
    pct_df = pd.read_csv(paths.results_statistics / "d08_percentile_analysis.csv")
    prim = pd.read_csv(paths.results_statistics / "d08_primary_summary.csv")
    prim_w = prim[prim["metric"] == "worst_coverage"]
    ties = pd.read_csv(paths.results_audits / "d02_threshold_ties.csv")

    configs = [
        ("E07_p20_inclusive", 20, "P20 <="),
        ("E07_p25_inclusive", 25, "P25 <="),
        ("E07_p30_inclusive", 30, "P30 <="),
        ("primary_30m_p35_len2_k2", 35, "P35 <="),
        ("E07_p40_inclusive", 40, "P40 <="),
        ("E07_p35_strict_lt", 35, "P35 < (strict)"),
    ]

    rows = []
    for cid, p_val, lbl in configs:
        comp_pol = "strict_lt" if "strict" in cid else "inclusive_le"
        t_sub = ties[
            (ties["travel_time_minutes"] == 30)
            if "travel_time_minutes" in ties.columns
            else ties["scenario_id"].str.contains("_30m_")
        ]
        t_sub = t_sub[
            (t_sub["nominal_percentile"] == p_val) & (t_sub["comparison_policy"] == comp_pol)
        ]
        realized_mean = (
            float(t_sub["realized_deficiency_pct"].mean()) if not t_sub.empty else float(p_val)
        )
        zero_thresh_pct = (
            float(t_sub["is_zero_threshold"].mean() * 100.0) if not t_sub.empty else 0.0
        )

        for m in ("M01_pamps_mean", "M02_pamps_worst", "B02_support_ranking"):
            if cid == "primary_30m_p35_len2_k2":
                cov = float(prim_w[prim_w["method_id"] == m]["mean"].iloc[0])
            else:
                cov = float(
                    pct_df[(pct_df["config_id"] == cid) & (pct_df["method_id"] == m)]["mean"].iloc[
                        0
                    ]
                )
            rows.append(
                {
                    "config_id": cid,
                    "label": lbl,
                    "nominal_percentile": p_val,
                    "realized_deficiency_pct": realized_mean,
                    "zero_threshold_pct": zero_thresh_pct,
                    "method_id": m,
                    "worst_coverage_pct": cov * 100.0,
                }
            )
    plot_df = pd.DataFrame(rows)
    sd_path, sd_hash = save_source_data(
        plot_df, figures_dir, "F12_percentile_and_ties_sensitivity.csv"
    )

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(DOUBLE_COL_IN, 3.05))
    lbls = [lbl for _, _, lbl in configs]
    x = np.arange(len(configs))

    # Panel A: Realized deficiency vs nominal & zero-threshold frequency
    m01_rows = plot_df[plot_df["method_id"] == "M01_pamps_mean"]
    ax_a.bar(
        x - 0.18,
        m01_rows["realized_deficiency_pct"],
        width=0.35,
        color=PALETTE["amber"],
        edgecolor="#1A1A1A",
        linewidth=0.5,
        label="Mean Realized Deficiency (%)",
    )
    ax_a.bar(
        x + 0.18,
        m01_rows["zero_threshold_pct"],
        width=0.35,
        color=PALETTE["vermilion"],
        edgecolor="#1A1A1A",
        linewidth=0.5,
        label="Zero-Valued Thresholds (%)",
    )
    ax_a.plot(
        x,
        m01_rows["nominal_percentile"],
        color="#1A1A1A",
        linestyle="--",
        marker="_",
        markersize=8,
        label="Nominal Percentile (%)",
    )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(lbls, fontsize=6.2, rotation=15)
    ax_a.set_ylabel("Percentage (%)")
    ax_a.set_title("A. Prevalence & Boundary-Tie Inflation")
    ax_a.legend(loc="upper left", fontsize=6.0)

    # Panel B: Resulting pattern coverage
    for m, lbl, c, mk in [
        ("M01_pamps_mean", "M01 PAMPS-Mean", PALETTE["blue"], "o"),
        ("M02_pamps_worst", "M02 PAMPS-Worst", PALETTE["navy"], "*"),
        ("B02_support_ranking", "B02 Support", PALETTE["sky"], "s"),
    ]:
        sub = plot_df[plot_df["method_id"] == m]
        ax_b.plot(
            x,
            sub["worst_coverage_pct"],
            color=c,
            marker=mk,
            linewidth=1.3,
            markersize=4.5,
            label=lbl,
        )
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(lbls, fontsize=6.2, rotation=15)
    ax_b.set_ylabel("Worst-Case Population Coverage (%)")
    ax_b.set_title("B. Coverage Sensitivity (Prevalence Shift)")
    ax_b.set_ylim(0, 50)
    ax_b.legend(loc="upper left", fontsize=6.2)

    fig.tight_layout(w_pad=1.0)
    meta = save_figure_variants(fig, figures_dir, "F12_percentile_and_ties_sensitivity")
    return {
        "fig_id": "F12",
        "outputs": meta,
        "source_data_path": str(sd_path),
        "source_data_hash": sd_hash,
    }


def generate_f13_pattern_length_budget(
    paths: ProjectPaths,
    figures_dir: Path,
) -> dict[str, Any]:
    """Generate pattern length x selection budget heatmap with infeasible cell (F13)."""
    e08 = pd.read_csv(paths.results_metrics / "d07_e08_pattern_configuration.csv")
    prim = pd.read_csv(paths.results_statistics / "d08_primary_summary.csv")

    lengths = [2, 3, 4]
    budgets = [1, 2, 3]
    rows = []
    for length in lengths:
        for k in budgets:
            if length == 2 and k == 2:
                cov = float(
                    prim[
                        (prim["method_id"] == "M01_pamps_mean")
                        & (prim["metric"] == "worst_coverage")
                    ]["mean"].iloc[0]
                )
                red = float(
                    prim[
                        (prim["method_id"] == "M01_pamps_mean")
                        & (prim["metric"] == "mean_pairwise_redundancy")
                    ]["mean"].iloc[0]
                )
                status = "feasible"
                pool_sz = 6
            elif length == 4 and k >= 2:
                cov = np.nan
                red = np.nan
                status = "infeasible" if k == 2 else "not_evaluated"
                pool_sz = 1
            else:
                cid = f"E08_len{length}_k{k}"
                sub = e08[(e08["config_id"] == cid) & (e08["method_id"] == "M01_pamps_mean")]
                w_row = sub[sub["metric"] == "worst_coverage"]
                r_row = sub[sub["metric"] == "mean_pairwise_redundancy"]
                cov = float(w_row["mean"].iloc[0]) if not w_row.empty else np.nan
                red = float(r_row["mean"].iloc[0]) if not r_row.empty else np.nan
                status = "feasible" if not w_row.empty else "not_evaluated"
                pool_sz = {2: 6, 3: 4, 4: 1}[length]
            rows.append(
                {
                    "pattern_length": length,
                    "budget_k": k,
                    "candidate_pool_size": pool_sz,
                    "status": status,
                    "m01_worst_coverage": cov,
                    "m01_redundancy": red,
                }
            )
    plot_df = pd.DataFrame(rows)
    sd_path, sd_hash = save_source_data(plot_df, figures_dir, "F13_pattern_length_budget_grid.csv")

    mat = np.full((len(lengths), len(budgets)), np.nan)
    for _, r in plot_df.iterrows():
        i = lengths.index(int(r["pattern_length"]))
        j = budgets.index(int(r["budget_k"]))
        mat[i, j] = r["m01_worst_coverage"] * 100.0 if pd.notna(r["m01_worst_coverage"]) else np.nan

    fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN * 0.72, 2.85))
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(color="#E2E8F0")
    im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=18, vmax=42)
    ax.grid(False)

    for i, length in enumerate(lengths):
        for j, k in enumerate(budgets):
            r = plot_df[(plot_df["pattern_length"] == length) & (plot_df["budget_k"] == k)].iloc[0]
            if r["status"] == "infeasible":
                ax.add_patch(
                    plt.Rectangle(
                        (j - 0.5, i - 0.5),
                        1,
                        1,
                        fill=False,
                        hatch="///",
                        edgecolor="#64748B",
                        linewidth=0.7,
                    )
                )
                ax.text(
                    j,
                    i,
                    "Infeasible\n(|P|=1 < k=2)",
                    ha="center",
                    va="center",
                    fontsize=6.0,
                    fontweight="bold",
                    color="#334155",
                )
            elif r["status"] == "not_evaluated":
                ax.text(
                    j,
                    i,
                    "N/A\n(|P|=1 < k=3)",
                    ha="center",
                    va="center",
                    fontsize=5.8,
                    color="#475569",
                )
            else:
                v = mat[i, j]
                txt_c = "white" if v > 31 else "#1A1A1A"
                red_str = (
                    f"\nRed={r['m01_redundancy'] * 100:.1f}%"
                    if pd.notna(r["m01_redundancy"])
                    else "\n(k=1: undef.)"
                )
                ax.text(
                    j,
                    i,
                    f"{v:.2f}%{red_str}",
                    ha="center",
                    va="center",
                    fontsize=6.3,
                    fontweight="bold",
                    color=txt_c,
                )

    ax.set_xticks(np.arange(len(budgets)))
    ax.set_xticklabels([f"Budget k={k}" for k in budgets])
    ax.set_yticks(np.arange(len(lengths)))
    ax.set_yticklabels(
        [f"Length={pat_len}\n(|P|={ {2: 6, 3: 4, 4: 1}[pat_len] })" for pat_len in lengths]
    )
    ax.set_title("E08: PAMPS-Mean Worst-Case Coverage by Length & Budget")
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    cbar.set_label("Worst-Case Coverage (%)", fontsize=6.8)
    fig.tight_layout()
    meta = save_figure_variants(fig, figures_dir, "F13_pattern_length_budget")
    return {
        "fig_id": "F13",
        "outputs": meta,
        "source_data_path": str(sd_path),
        "source_data_hash": sd_hash,
    }


def generate_f15_mean_worst_agreement(
    paths: ProjectPaths,
    figures_dir: Path,
) -> dict[str, Any]:
    """Generate M01 vs M02 selection agreement and coverage divergence figure (F15)."""
    mw = pd.read_csv(paths.results_statistics / "d08_mean_worst_analysis.csv")
    mw["is_infeasible_config"] = mw["config_id"] == "E08_len4_k2"
    mw["feasible_agree_count"] = np.where(
        mw["is_infeasible_config"], 0, mw["n_identical_selections"]
    )
    mw["feasible_disagree_count"] = np.where(
        mw["is_infeasible_config"], 0, mw["n_differing_selections"]
    )
    sd_path, sd_hash = save_source_data(mw, figures_dir, "F15_mean_vs_worst_agreement.csv")

    # Focus panel on diverging + infeasible + primary summary rows
    focus_cfgs = [
        "primary_30m_p35_len2_k2",
        "E07_p35_strict_lt",
        "E08_len2_k1",
        "E08_len2_k3",
        "E08_len3_k1",
        "E08_len3_k2",
        "E08_len3_k3",
        "E08_len4_k1",
        "E08_len4_k2",
    ]
    sub = mw[mw["config_id"].isin(focus_cfgs)].copy()
    sub = sub.set_index("config_id").reindex(focus_cfgs).reset_index()

    fig, (ax_cnt, ax_diff) = plt.subplots(1, 2, figsize=(DOUBLE_COL_IN, 3.35), sharey=True)
    y = np.arange(len(sub))[::-1]

    # Panel A: Stacked counts (Agree, Disagree, Infeasible)
    agree = sub["feasible_agree_count"].to_numpy()
    disagree = sub["feasible_disagree_count"].to_numpy()
    infeas = np.where(sub["is_infeasible_config"], sub["n_folds"], 0)

    ax_cnt.barh(
        y,
        agree,
        color=PALETTE["teal"],
        edgecolor="#1A1A1A",
        lw=0.5,
        label="Feasible Identical (893/1,128)",
    )
    ax_cnt.barh(
        y,
        disagree,
        left=agree,
        color=PALETTE["amber"],
        edgecolor="#1A1A1A",
        lw=0.5,
        label="Different Selection (188/1,128)",
    )
    ax_cnt.barh(
        y,
        infeas,
        left=agree + disagree,
        color=PALETTE["lightgrey"],
        hatch="///",
        edgecolor="#475569",
        lw=0.5,
        label="Infeasible (47 folds: len4_k2)",
    )
    ax_cnt.set_xlabel("Grouped-CV Folds (N = 47 per config)")
    ax_cnt.set_title("A. Selection Agreement (18/24 Configs 100% Identical)")
    ax_cnt.legend(loc="lower right", fontsize=5.8)

    # Panel B: Held-out M02 - M01 worst-case & mean-case coverage difference (pp)
    w_diff = sub["mean_heldout_worst_diff_m02_minus_m01"].fillna(0.0) * 100.0
    m_diff = sub["mean_heldout_mean_diff_m02_minus_m01"].fillna(0.0) * 100.0
    h = 0.34
    for idx, yi in enumerate(y):
        if sub.loc[idx, "is_infeasible_config"]:
            ax_diff.text(
                0.0, yi, "Infeasible", ha="center", va="center", fontsize=6.2, color="#475569"
            )
            continue
        ax_diff.barh(
            yi + h / 2,
            w_diff.iloc[idx],
            height=h,
            color=PALETTE["blue"],
            edgecolor="#1A1A1A",
            lw=0.4,
            label="Worst Cov. (M02 - M01)" if idx == 0 else None,
        )
        ax_diff.barh(
            yi - h / 2,
            m_diff.iloc[idx],
            height=h,
            color=PALETTE["vermilion"],
            edgecolor="#1A1A1A",
            lw=0.4,
            label="Mean Cov. (M02 - M01)" if idx == 0 else None,
        )
    ax_diff.axvline(0.0, color="#1A1A1A", linewidth=0.85)
    ax_diff.set_xlabel("Held-Out Coverage Difference: M02 minus M01 (pp)")
    ax_diff.set_title("B. Held-Out Coverage Trade-Off")
    ax_diff.set_xlim(-2.2, 2.7)
    ax_diff.legend(loc="lower right", fontsize=5.8)

    ax_cnt.set_yticks(y)
    ax_cnt.set_yticklabels(sub["config_id"], fontsize=6.4)
    fig.tight_layout(w_pad=1.0)
    meta = save_figure_variants(fig, figures_dir, "F15_mean_worst_agreement")
    return {
        "fig_id": "F15",
        "outputs": meta,
        "source_data_path": str(sd_path),
        "source_data_hash": sd_hash,
    }
