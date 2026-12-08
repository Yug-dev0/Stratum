from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class ScenarioConfig:
    name: str                           # "easy" | "medium" | "hard"
    num_apps: int                       # number of active apps to generate
    base_incident_multiplier: float
    high_severity_incident_multiplier: float
    fairness_drift_multiplier: float
    audit_probability: float
    strict_mode_probability: float
    review_capacity_limit: int
    incident_response_capacity_limit: int
    experimental_model_ratio: float
    delayed_penalty_multiplier: float
    kpi_volatility_multiplier: float
    review_cost_multiplier: float
    incident_penalty_multiplier: float

    def summary(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary dictionary of scenario parameters."""
        return asdict(self)

EASY_SCENARIO = ScenarioConfig(
    name="easy",
    num_apps=1,
    base_incident_multiplier=1.0,
    high_severity_incident_multiplier=1.0,
    fairness_drift_multiplier=1.0,
    audit_probability=0.01,
    strict_mode_probability=0.00,
    review_capacity_limit=150,
    incident_response_capacity_limit=20,
    experimental_model_ratio=0.0,      # starts completely stable
    delayed_penalty_multiplier=1.0,
    kpi_volatility_multiplier=1.0,
    review_cost_multiplier=0.1,        # Practically free safety in easy
    incident_penalty_multiplier=1.0
)

MEDIUM_SCENARIO = ScenarioConfig(
    name="medium",
    num_apps=1,
    base_incident_multiplier=1.5,
    high_severity_incident_multiplier=1.5,
    fairness_drift_multiplier=1.5,
    audit_probability=0.05,
    strict_mode_probability=0.02,
    review_capacity_limit=120,         # Reasonable buffer
    incident_response_capacity_limit=10,
    experimental_model_ratio=0.2,      # Occasional risk upfront
    delayed_penalty_multiplier=1.5,
    kpi_volatility_multiplier=1.5,
    review_cost_multiplier=0.5,        # Subsidized safety
    incident_penalty_multiplier=3.0    # Heavily punishes passivity
)

HARD_SCENARIO = ScenarioConfig(
    name="hard",
    num_apps=1,
    base_incident_multiplier=2.5,
    high_severity_incident_multiplier=3.0,
    fairness_drift_multiplier=2.5,
    audit_probability=0.10,            # High but manageable
    strict_mode_probability=0.05,
    review_capacity_limit=80,          # Constrained, but allows conservative baseline to act sometimes
    incident_response_capacity_limit=5,
    experimental_model_ratio=0.5,      # 50% chance of experimental start
    delayed_penalty_multiplier=2.5,
    kpi_volatility_multiplier=2.0,
    review_cost_multiplier=1.0,        # Full price for safety
    incident_penalty_multiplier=2.0    # Retains native multipliers mostly
)

SCENARIOS = {
    "easy": EASY_SCENARIO,
    "medium": MEDIUM_SCENARIO,
    "hard": HARD_SCENARIO,
}


def get_scenario(difficulty: str) -> ScenarioConfig:
    """Look up a scenario configuration by difficulty name, raising ValueError if unknown."""
    key = str(difficulty).strip().lower()
    if key not in SCENARIOS:
        raise ValueError(f"Unsupported difficulty '{difficulty}'. Expected one of {sorted(SCENARIOS)}.")
    return SCENARIOS[key]
