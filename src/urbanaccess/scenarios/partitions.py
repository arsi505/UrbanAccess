"""Geographical connected-component grouping and experimental partition builders."""

from collections import deque
from typing import Any


def build_geographical_groups(
    eligible_cities: list[str],
    city_geoids: dict[str, set[str]],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Group eligible urban areas into connected components sharing >=1 tract GEOID."""
    cities = sorted(eligible_cities)
    adj: dict[str, set[str]] = {c: set() for c in cities}
    shared_pairs: list[tuple[str, str, int]] = []

    for i in range(len(cities)):
        c1 = cities[i]
        g1 = city_geoids[c1]
        for j in range(i + 1, len(cities)):
            c2 = cities[j]
            shared = len(g1 & city_geoids[c2])
            if shared > 0:
                adj[c1].add(c2)
                adj[c2].add(c1)
                shared_pairs.append((c1, c2, shared))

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

    components.sort(key=lambda c: c[0])

    group_rows: list[dict[str, Any]] = []
    city_to_group: dict[str, str] = {}
    for idx, comp in enumerate(components):
        group_id = f"geo_group_{idx:02d}"
        union_geoids: set[str] = set()
        raw_tract_sum = 0
        for c in comp:
            city_to_group[c] = group_id
            union_geoids |= city_geoids[c]
            raw_tract_sum += len(city_geoids[c])
        group_rows.append(
            {
                "geo_group_id": group_id,
                "city_count": len(comp),
                "cities": "|".join(comp),
                "raw_tract_sum": raw_tract_sum,
                "unique_geoid_count": len(union_geoids),
                "has_cross_city_overlap": len(comp) > 1,
            }
        )

    return group_rows, city_to_group


def build_historical_partition(
    eligible_cities: list[str],
    dev_cities: list[str],
    city_to_group: dict[str, str],
) -> dict[str, Any]:
    """Build Partition Family A: historical 5-city development vs remaining eligible cities."""
    eligible_set = set(eligible_cities)
    dev_sorted = sorted(c for c in dev_cities if c in eligible_set)
    dev_groups = {city_to_group[c] for c in dev_sorted}
    eval_sorted = sorted(c for c in eligible_cities if c not in set(dev_sorted))
    eval_groups = {city_to_group[c] for c in eval_sorted}

    return {
        "partition_family": "A_historical_pilot_reproduction",
        "description": (
            "Reproduces Phase 7 pilot split (5 development cities vs remaining eligible cities). "
            "Evaluation cities are exploratory reference only, not untouched holdout data."
        ),
        "development_cities": dev_sorted,
        "evaluation_cities": eval_sorted,
        "development_groups": sorted(dev_groups),
        "evaluation_groups": sorted(eval_groups),
        "group_overlap": sorted(dev_groups & eval_groups),
    }


def build_grouped_cv_folds(
    group_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build Partition Family B: deterministic leave-one-geographical-group-out CV folds."""
    all_groups = [r["geo_group_id"] for r in group_rows]
    group_to_cities = {r["geo_group_id"]: r["cities"].split("|") for r in group_rows}

    folds: list[dict[str, Any]] = []
    for eval_group in all_groups:
        train_groups = [g for g in all_groups if g != eval_group]
        train_cities = sorted(c for g in train_groups for c in group_to_cities[g])
        eval_cities = sorted(group_to_cities[eval_group])
        folds.append(
            {
                "fold_id": f"fold_{eval_group}",
                "eval_group": eval_group,
                "train_groups": train_groups,
                "eval_cities": eval_cities,
                "train_cities": train_cities,
            }
        )
    return folds


def validate_partitions_no_leakage(
    historical_partition: dict[str, Any],
    cv_folds: list[dict[str, Any]],
    city_geoids: dict[str, set[str]],
) -> list[dict[str, Any]]:
    """Verify zero city and zero GEOID leakage across all frozen experimental partitions."""
    validation_rows: list[dict[str, Any]] = []

    # Check Partition Family A
    dev_c = set(historical_partition["development_cities"])
    eval_c = set(historical_partition["evaluation_cities"])
    dev_g = set().union(*(city_geoids[c] for c in dev_c)) if dev_c else set()
    eval_g = set().union(*(city_geoids[c] for c in eval_c)) if eval_c else set()
    validation_rows.append(
        {
            "partition_id": "historical_pilot_reproduction",
            "train_city_count": len(dev_c),
            "eval_city_count": len(eval_c),
            "shared_cities": len(dev_c & eval_c),
            "shared_geoids": len(dev_g & eval_g),
            "leakage_free": (len(dev_c & eval_c) == 0 and len(dev_g & eval_g) == 0),
        }
    )

    # Check Partition Family B
    for fold in cv_folds:
        tr_c = set(fold["train_cities"])
        ev_c = set(fold["eval_cities"])
        tr_g = set().union(*(city_geoids[c] for c in tr_c)) if tr_c else set()
        ev_g = set().union(*(city_geoids[c] for c in ev_c)) if ev_c else set()
        validation_rows.append(
            {
                "partition_id": fold["fold_id"],
                "train_city_count": len(tr_c),
                "eval_city_count": len(ev_c),
                "shared_cities": len(tr_c & ev_c),
                "shared_geoids": len(tr_g & ev_g),
                "leakage_free": (len(tr_c & ev_c) == 0 and len(tr_g & ev_g) == 0),
            }
        )

    if not all(r["leakage_free"] for r in validation_rows):
        raise AssertionError("GEOID or city leakage detected in experimental partitions!")
    return validation_rows
