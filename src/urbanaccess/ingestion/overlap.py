"""Cross-city geographical overlap and population uniqueness audit."""

from collections import defaultdict, deque
from typing import Any

import pandas as pd


def audit_cross_city_overlap(
    city_tract_records: dict[str, pd.DataFrame],
) -> tuple[list[dict[str, Any]], pd.DataFrame, dict[str, Any]]:
    """Audit shared census tract GEOIDs, population consistency, and connected components."""
    cities = sorted(city_tract_records.keys())

    # Map geoid -> list of (city_id, popu_float_or_nan)
    geoid_to_cities: dict[str, list[tuple[str, float]]] = defaultdict(list)
    city_geoid_pop: dict[str, dict[str, float]] = {}

    for city in cities:
        df = city_tract_records[city]
        # Use unique geoids per city (first non-null popu for cross-city comparison;
        # intra-city conflicts are audited separately)
        dedup = df.drop_duplicates(subset=["geoid"], keep="first")
        pop_map: dict[str, float] = {}
        for gid, pop_val in zip(dedup["geoid"].astype(str), dedup["popu"]):
            pop_f = float(pop_val) if pd.notna(pop_val) else float("nan")
            pop_map[gid] = pop_f
            geoid_to_cities[gid].append((city, pop_f))
        city_geoid_pop[city] = pop_map

    # Build pairwise overlap counts and matrix
    matrix = pd.DataFrame(0, index=cities, columns=cities, dtype=int)
    for city in cities:
        matrix.loc[city, city] = len(city_geoid_pop[city])

    pair_stats: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {"shared": 0, "identical_pop": 0, "conflicting_pop": 0}
    )

    conflicting_pop_geoids = 0
    unique_non_conflicting_pop = 0.0
    for gid, entries in geoid_to_cities.items():
        valid_pops = {p for _, p in entries if pd.notna(p)}
        if len(valid_pops) == 1:
            unique_non_conflicting_pop += next(iter(valid_pops))
        elif len(valid_pops) > 1:
            conflicting_pop_geoids += 1

        if len(entries) > 1:
            involved_cities = sorted({c for c, _ in entries})
            for i in range(len(involved_cities)):
                for j in range(i + 1, len(involved_cities)):
                    c1, c2 = involved_cities[i], involved_cities[j]
                    p1 = city_geoid_pop[c1].get(gid, float("nan"))
                    p2 = city_geoid_pop[c2].get(gid, float("nan"))
                    pair_stats[(c1, c2)]["shared"] += 1
                    if pd.notna(p1) and pd.notna(p2) and p1 == p2:
                        pair_stats[(c1, c2)]["identical_pop"] += 1
                    else:
                        pair_stats[(c1, c2)]["conflicting_pop"] += 1

    overlap_rows: list[dict[str, Any]] = []
    adj: dict[str, set[str]] = {c: set() for c in cities}
    for (c1, c2), stats in sorted(pair_stats.items()):
        matrix.loc[c1, c2] = stats["shared"]
        matrix.loc[c2, c1] = stats["shared"]
        adj[c1].add(c2)
        adj[c2].add(c1)
        overlap_rows.append(
            {
                "city_a": c1,
                "city_b": c2,
                "shared_geoid_count": stats["shared"],
                "identical_population_count": stats["identical_pop"],
                "conflicting_population_count": stats["conflicting_pop"],
            }
        )

    # Connected components of cities sharing at least one tract
    visited: set[str] = set()
    components: list[list[str]] = []
    for city in cities:
        if city in visited:
            continue
        comp: list[str] = []
        queue = deque([city])
        visited.add(city)
        while queue:
            curr = queue.popleft()
            comp.append(curr)
            for nxt in sorted(adj[curr]):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        components.append(sorted(comp))

    multi_city_components = [c for c in components if len(c) > 1]
    summary = {
        "total_cities": len(cities),
        "total_unique_geoids": len(geoid_to_cities),
        "shared_geoids_across_cities": sum(1 for v in geoid_to_cities.values() if len(v) > 1),
        "conflicting_pop_geoids_across_cities": conflicting_pop_geoids,
        "unique_non_conflicting_population": unique_non_conflicting_pop,
        "overlapping_city_pairs": len(overlap_rows),
        "connected_components_count": len(components),
        "multi_city_overlap_components": multi_city_components,
    }
    return overlap_rows, matrix, summary
