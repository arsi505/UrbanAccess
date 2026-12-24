"""Deterministic scenario catalog generation."""

from typing import Any

import pandas as pd

from urbanaccess.scenarios.definitions import (
    ComparisonPolicy,
    PopulationPolicy,
    ScenarioSpec,
    ScenarioTier,
)


def make_scenario_id(
    mode: str,
    travel_time_minutes: int,
    percentile: int,
    comparison_policy: ComparisonPolicy = "inclusive_le",
    population_policy: PopulationPolicy = "retain_zero_pop",
) -> str:
    """Construct a deterministic, human-readable scenario identifier."""
    base = f"{mode}_{travel_time_minutes}m_p{percentile}"
    if comparison_policy == "inclusive_le" and population_policy == "retain_zero_pop":
        return base
    suffix_parts: list[str] = []
    if comparison_policy != "inclusive_le":
        suffix_parts.append(comparison_policy)
    if population_policy != "retain_zero_pop":
        suffix_parts.append(population_policy)
    return f"{base}__{'__'.join(suffix_parts)}"


def build_core_scenario_catalog(data_cfg: dict[str, Any]) -> list[ScenarioSpec]:
    """Generate the 75 core mode x travel-time x percentile scenario configurations."""
    modes: list[str] = list(data_cfg["scenarios"]["transportation_modes"])
    times: list[int] = [int(t) for t in data_cfg["scenarios"]["sensitivity_travel_times_minutes"]]
    percentiles: list[int] = [int(p) for p in data_cfg["deficiency"]["sensitivity_percentiles"]]

    primary_time = int(data_cfg["scenarios"]["primary_travel_time_minutes"])
    primary_pct = int(data_cfg["deficiency"]["primary_percentile"])

    catalog: list[ScenarioSpec] = []
    for mode in modes:
        for t in times:
            for pct in percentiles:
                tier: ScenarioTier = (
                    "primary" if (t == primary_time and pct == primary_pct) else "sensitivity"
                )
                catalog.append(
                    ScenarioSpec(
                        scenario_id=make_scenario_id(mode, t, pct),
                        mode=mode,
                        travel_time_minutes=t,
                        percentile=pct,
                        comparison_policy="inclusive_le",
                        population_policy="retain_zero_pop",
                        tier=tier,
                    )
                )
    return catalog


def build_alternative_policy_scenarios(data_cfg: dict[str, Any]) -> list[ScenarioSpec]:
    """Generate sensitivity scenarios for strict_lt and exclude_zero_pop at primary time/pct."""
    modes: list[str] = list(data_cfg["scenarios"]["transportation_modes"])
    primary_time = int(data_cfg["scenarios"]["primary_travel_time_minutes"])
    primary_pct = int(data_cfg["deficiency"]["primary_percentile"])

    alt_specs: list[ScenarioSpec] = []
    for mode in modes:
        alt_specs.append(
            ScenarioSpec(
                scenario_id=make_scenario_id(
                    mode, primary_time, primary_pct, comparison_policy="strict_lt"
                ),
                mode=mode,
                travel_time_minutes=primary_time,
                percentile=primary_pct,
                comparison_policy="strict_lt",
                population_policy="retain_zero_pop",
                tier="sensitivity",
            )
        )
        alt_specs.append(
            ScenarioSpec(
                scenario_id=make_scenario_id(
                    mode, primary_time, primary_pct, population_policy="exclude_zero_pop"
                ),
                mode=mode,
                travel_time_minutes=primary_time,
                percentile=primary_pct,
                comparison_policy="inclusive_le",
                population_policy="exclude_zero_pop",
                tier="sensitivity",
            )
        )
    return alt_specs


def catalog_to_dataframe(specs: list[ScenarioSpec]) -> pd.DataFrame:
    """Convert scenario specifications into a deterministically ordered DataFrame."""
    df = pd.DataFrame([s.to_dict() for s in specs])
    if not df["scenario_id"].is_unique:
        raise ValueError("Duplicate scenario_id detected in scenario catalog.")
    return df
