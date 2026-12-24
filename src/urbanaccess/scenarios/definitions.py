"""Scenario definitions and canonical item ordering for UrbanAccess."""

from dataclasses import dataclass
from typing import Literal

ComparisonPolicy = Literal["inclusive_le", "strict_lt"]
PopulationPolicy = Literal["retain_zero_pop", "exclude_zero_pop"]
ScenarioTier = Literal["primary", "sensitivity"]

CANONICAL_CATEGORIES: tuple[str, ...] = (
    "grocery",
    "healthcare",
    "education",
    "social_support",
)

CANONICAL_ITEM_NAMES: tuple[str, ...] = (
    "Grocery",
    "Healthcare",
    "Education",
    "Social support",
)

DEFICIT_COLUMNS: tuple[str, ...] = (
    "grocery_deficit",
    "healthcare_deficit",
    "education_deficit",
    "social_support_deficit",
)

CATEGORY_TO_DEFICIT_COL: dict[str, str] = dict(zip(CANONICAL_CATEGORIES, DEFICIT_COLUMNS))


@dataclass(frozen=True)
class ScenarioSpec:
    """Formal specification of an accessibility evaluation scenario."""

    scenario_id: str
    mode: str
    travel_time_minutes: int
    percentile: int
    comparison_policy: ComparisonPolicy
    population_policy: PopulationPolicy
    tier: ScenarioTier

    def to_dict(self) -> dict[str, object]:
        """Serialize scenario specification to a flat dictionary."""
        return {
            "scenario_id": self.scenario_id,
            "mode": self.mode,
            "travel_time_minutes": self.travel_time_minutes,
            "percentile": self.percentile,
            "comparison_policy": self.comparison_policy,
            "population_policy": self.population_policy,
            "tier": self.tier,
        }
