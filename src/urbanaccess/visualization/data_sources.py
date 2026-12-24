"""Verified data-source loaders and plotting-data persistence for D09."""

from __future__ import annotations

import gzip
import hashlib
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from urbanaccess.paths import ProjectPaths


def sha256_file(path: Path) -> str:
    """Compute uppercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def save_source_data(
    df: pd.DataFrame,
    figures_dir: Path,
    filename: str,
) -> tuple[Path, str]:
    """Save derived plotting DataFrame to results/figures/source_data/ and return path & hash."""
    out_dir = figures_dir / "source_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    df.to_csv(out_path, index=False)
    return out_path, sha256_file(out_path)


def load_city_coordinates(paths: ProjectPaths) -> pd.DataFrame:
    """Load verified city centroids from processed tracts plus Louisville from raw archive."""
    tracts = pd.read_parquet(
        paths.data_processed / "accessibility_tracts.parquet",
        columns=["city_id", "geoid", "popu", "lat", "lon", "geo_group_id"],
    )
    city_df = (
        tracts.groupby(["city_id", "geo_group_id"], as_index=False)
        .agg(
            n_tracts=("geoid", "count"),
            total_population=("popu", "sum"),
            lat=("lat", "mean"),
            lon=("lon", "mean"),
        )
        .sort_values("city_id")
        .reset_index(drop=True)
    )
    city_df["eligible"] = True

    hist_dev = {"austin", "boston", "chicago", "miami", "seattle"}
    multi_group_ids = set(
        city_df.groupby("geo_group_id")["city_id"].nunique().loc[lambda s: s > 1].index
    )

    def _classify(row: pd.Series) -> str:
        if not bool(row["eligible"]):
            return "Excluded (Louisville)"
        if row["city_id"] in hist_dev:
            return "Eligible (Historical Dev, 5)"
        if row["geo_group_id"] in multi_group_ids:
            return "Eligible (Multi-City Group, 4)"
        return "Eligible (Single-City Group, 40)"

    # Stream Louisville tract centroids directly from frozen raw archive (read-only)
    raw_zip = paths.data_raw / "access.zip"
    if raw_zip.exists():
        with zipfile.ZipFile(raw_zip, "r") as zf:
            lou_members = [m for m in zf.namelist() if "louisville" in m.lower()]
            if lou_members:
                with zf.open(lou_members[0]) as raw_gz, gzip.GzipFile(fileobj=raw_gz) as gz:
                    lou_raw = pd.read_csv(
                        gz,
                        usecols=["geoid", "level", "popu", "lat", "lon"],
                        dtype={"geoid": str, "level": str},
                    )
                lou_tracts = lou_raw[lou_raw["level"] == "tract"]
                lou_row = pd.DataFrame(
                    [
                        {
                            "city_id": "louisville",
                            "geo_group_id": "excluded",
                            "n_tracts": int(len(lou_tracts)),
                            "total_population": float(lou_tracts["popu"].sum()),
                            "lat": float(lou_tracts["lat"].mean()),
                            "lon": float(lou_tracts["lon"].mean()),
                            "eligible": False,
                        }
                    ]
                )
                city_df = pd.concat([city_df, lou_row], ignore_index=True)

    city_df["city_category"] = city_df.apply(_classify, axis=1)
    return city_df.sort_values("city_id").reset_index(drop=True)


def load_all_city_pattern_support(paths: ProjectPaths) -> pd.DataFrame:
    """Compute descriptive all-city ordinary & population-weighted pair support from D02."""
    from urbanaccess.scenarios.definitions import CANONICAL_ITEM_NAMES, DEFICIT_COLUMNS

    col_map = {
        k.lower().replace(" ", "_"): v for k, v in zip(CANONICAL_ITEM_NAMES, DEFICIT_COLUMNS)
    }
    scenarios = ["walking_30m_p35", "cycling_30m_p35", "driving_30m_p35"]
    pairs = [
        ("grocery", "healthcare"),
        ("grocery", "education"),
        ("grocery", "social_support"),
        ("healthcare", "education"),
        ("healthcare", "social_support"),
        ("education", "social_support"),
    ]
    rows: list[dict[str, Any]] = []
    for scen in scenarios:
        df = pd.read_parquet(paths.data_processed / "transactions" / f"{scen}.parquet")
        n_total = len(df)
        w = df["popu"].to_numpy(dtype=float)
        w_total = float(w.sum())
        for a, b in pairs:
            mask = (df[col_map[a]].to_numpy() == 1) & (df[col_map[b]].to_numpy() == 1)
            ord_sup = float(mask.sum() / n_total)
            wt_sup = float(w[mask].sum() / w_total) if w_total > 0 else 0.0
            rows.append(
                {
                    "scenario_id": scen,
                    "pattern": f"{a} + {b}",
                    "item_a": a,
                    "item_b": b,
                    "n_tracts": n_total,
                    "ordinary_support": ord_sup,
                    "weighted_support": wt_sup,
                    "is_frequent_005": ord_sup >= 0.05,
                    "is_pamps_primary": (
                        f"{a} + {b}" in {"grocery + education", "healthcare + social_support"}
                    ),
                }
            )
    return pd.DataFrame(rows)
