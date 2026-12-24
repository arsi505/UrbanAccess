"""Figure manifest, contact sheet, local HTML gallery, and D09 manifests."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import matplotlib.image as mpimg
import matplotlib.pyplot as plt

from urbanaccess.paths import ProjectPaths
from urbanaccess.visualization.captions import FIGURE_CAPTIONS
from urbanaccess.visualization.data_sources import sha256_file


def _git_revision(root: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        return res.stdout.strip() if res.returncode == 0 else "uncommitted_initial_branch"
    except Exception:
        return "unavailable"


def build_figure_manifest(
    figures_dir: Path,
    figure_records: list[dict[str, Any]],
) -> Path:
    """Build machine-readable results/figures/figure_manifest.json."""
    entries: list[dict[str, Any]] = []
    for rec in figure_records:
        fid = rec["fig_id"]
        cap = FIGURE_CAPTIONS[fid]
        outs = rec["outputs"]
        entries.append(
            {
                "figure_id": fid,
                "title": cap["title"],
                "configuration": cap["config"],
                "approved_claims": cap["claims"],
                "caption": cap["caption"],
                "source_data_path": rec.get("source_data_path"),
                "source_data_hash": rec.get("source_data_hash"),
                "outputs": {
                    "png": outs["png"],
                    "png_sha256": sha256_file(Path(outs["png"])),
                    "svg": outs["svg"],
                    "svg_sha256": sha256_file(Path(outs["svg"])),
                    "pdf": outs["pdf"],
                    "pdf_sha256": sha256_file(Path(outs["pdf"])),
                },
                "width_inches": outs["width_inches"],
                "height_inches": outs["height_inches"],
                "dpi": outs["dpi"],
                "validation_status": "verified",
            }
        )
    out_path = figures_dir / "figure_manifest.json"
    out_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    return out_path


def build_contact_sheet_and_gallery(
    figures_dir: Path,
    figure_records: list[dict[str, Any]],
) -> tuple[Path, Path]:
    """Generate a contact sheet PNG and supplementary HTML gallery under previews/."""
    previews_dir = figures_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    # 5x4 contact sheet for up to 20 figures
    n_figs = len(figure_records)
    cols = 4
    rows = (n_figs + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14.0, rows * 2.8))
    axes_flat = axes.flatten()
    for idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if idx < n_figs:
            rec = figure_records[idx]
            img = mpimg.imread(rec["outputs"]["png"])
            ax.imshow(img)
            ax.set_title(
                f"{rec['fig_id']}: {FIGURE_CAPTIONS[rec['fig_id']]['title'][:36]}",
                fontsize=7.5,
                pad=2,
            )
    fig.tight_layout(pad=0.6)
    contact_path = previews_dir / "contact_sheet.png"
    fig.savefig(contact_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Static HTML gallery for local visual inspection
    html_parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        "<title>UrbanAccess D09 Figure Gallery</title>",
        "<style>body{font-family:Arial,sans-serif;max-width:1100px;margin:24px auto;"
        "color:#1a1a1a;} .card{border:1px solid #ddd;padding:14px;margin:18px 0;"
        "border-radius:6px;} img{max-width:100%;height:auto;border:1px solid #eee;}"
        "</style></head><body>",
        "<h1>UrbanAccess — D09 Publication Figure Gallery</h1>",
    ]
    for rec in figure_records:
        fid = rec["fig_id"]
        info = FIGURE_CAPTIONS[fid]
        rel_png = f"../png/{Path(rec['outputs']['png']).name}"
        html_parts.append(
            f"<div class='card'><h2>{fid}: {info['title']}</h2>"
            f"<p><strong>Config:</strong> {info['config']} | "
            f"<strong>Claims:</strong> {info['claims']}</p>"
            f"<img src='{rel_png}' alt='{fid}'/>"
            f"<p>{info['caption']}</p></div>"
        )
    html_parts.append("</body></html>")
    gallery_path = previews_dir / "figure_gallery.html"
    gallery_path.write_text("\n".join(html_parts), encoding="utf-8")
    return contact_path, gallery_path


def write_d09_manifests(
    paths: ProjectPaths,
    input_check: dict[str, Any],
    source_check: dict[str, Any],
    figure_records: list[dict[str, Any]],
    table_result: dict[str, Any],
    extra_files: list[Path],
) -> tuple[Path, Path]:
    """Write data/manifests/d09_input_manifest.json and d09_output_manifest.json."""
    in_manifest = {
        "phase": "D09",
        "protocol_version": "1.0.0-D07-frozen",
        "git_revision": _git_revision(paths.root),
        "frozen_input_verification": input_check,
        "d08_baseline_source_verification": source_check,
    }
    in_path = paths.data_manifests / "d09_input_manifest.json"
    in_path.write_text(json.dumps(in_manifest, indent=2), encoding="utf-8")

    outputs: dict[str, str] = {}
    for rec in figure_records:
        for fmt in ("png", "svg", "pdf"):
            p = Path(rec["outputs"][fmt])
            outputs[str(p.relative_to(paths.root)).replace("\\", "/")] = sha256_file(p)
        if rec.get("source_data_path"):
            sp = Path(rec["source_data_path"])
            outputs[str(sp.relative_to(paths.root)).replace("\\", "/")] = sha256_file(sp)
    for t in table_result["tables"]:
        for key in ("csv_path", "markdown_path", "latex_path"):
            p = Path(t[key])
            outputs[str(p.relative_to(paths.root)).replace("\\", "/")] = sha256_file(p)
    for ef in extra_files:
        if ef.exists():
            outputs[str(ef.relative_to(paths.root)).replace("\\", "/")] = sha256_file(ef)

    out_manifest = {
        "phase": "D09",
        "git_revision": _git_revision(paths.root),
        "n_figures": len(figure_records),
        "n_tables": len(table_result["tables"]),
        "outputs": outputs,
    }
    out_path = paths.data_manifests / "d09_output_manifest.json"
    out_path.write_text(json.dumps(out_manifest, indent=2), encoding="utf-8")
    return in_path, out_path
