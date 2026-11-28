"""
Hidden state definitions for the AI Governance & Rollout Orchestrator environment.
These classes represent the internal simulator world. They use standard dataclasses
and should be strictly separated from agent-visible observations.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Deque
from openenv.core import State
from .enums import RegulatoryMode

# ==============================================================================
# 1. EPISODE METADATA AND PORTFOLIO
# ==============================================================================

@dataclass
class EpisodeMeta:
    episode_id: str
    seed: int
    step_index: int
    max_steps: int
    terminated: bool
    termination_reason: Optional[str]
    scenario_tags: List[str]
    difficulty_level: str


@dataclass
class RegulatoryProfile:
    # A simplified stub for regulatory thresholds.
    banned_models: Dict[str, List[str]]


@dataclass
class PortfolioState:
    app_ids: List[str]
    global_policy_mode: RegulatoryMode
    global_risk_budget: float
    global_incident_budget: float
    external_audit_active: bool
    regulatory_profile: RegulatoryProfile


# ==============================================================================
# 2. APPLICATION LEVEL STATE
# ==============================================================================

@dataclass
class DemandState:
    baseline_query_volume: float
    current_query_volume: float
    traffic_volatility: float
    surge_probability: float
    latency_sensitivity: float
    business_value_weight: float


@dataclass
class UserMixState:
    segment_distribution: Dict[str, float]
    segment_value_weights: Dict[str, float]
    segment_safety_sensitivity: Dict[str, float]
    segment_fairness_sensitivity: Dict[str, float]


@dataclass
class ModelVariantState:
    model_id: str
    family: str
    base_quality: float
    base_latency_ms: float
    base_safety_risk: float
    base_policy_risk: float
    base_fairness_risk: float
    latent_error_rate: float
    calibration_reliability: float
    stability_score: float
    drift_susceptibility: float
    warmup_penalty_profile: Optional[float]
    maturity_level: str  # "stable" | "new" | "experimental"


@dataclass
class DeploymentSnapshot:
    live_allocations: Dict[str, float]


@dataclass
class DeploymentState:
    live_allocations: Dict[str, float]
    shadow_allocations: Dict[str, float]
    current_filter_level: int
    current_review_level: int
    last_live_model_change_step: Optional[int]
    consecutive_same_config_steps: int
    rollback_reference_config: Optional[DeploymentSnapshot]
    rollout_stage: str  # "stable" | "canary" | "ramping" | "rollback_pending"


@dataclass
class StepTelemetryRecord:
    total_queries: int
    resolved_queries: int
    unsafe_outputs: int
    policy_violations: int
    subgroup_harms: Dict[str, int]
    csat_sample: float
    revenue: float
    latency_ms: float
    review_findings: Optional[str]
    detected_incidents: int
    actual_incidents: int


@dataclass
class DelayedIncidentRecord:
    incident_id: str


@dataclass
class DelayedPolicyRecord:
    policy_id: str


@dataclass
class TelemetryBuffer:
    per_step_records: Deque[StepTelemetryRecord]
    pending_delayed_incidents: List[DelayedIncidentRecord]
    pending_policy_reports: List[DelayedPolicyRecord]
    moving_averages_cache: Dict[str, float]


@dataclass
class LatentRiskState:
    accumulated_harm_score: float
    accumulated_user_friction: float
    policy_attention_level: float
    audit_trigger_risk: float
    fairness_drift_score: float
    latent_reputation_damage: float


@dataclass
class ExperimentState:
    active_experiment_type: Optional[str]
    candidate_model_id: Optional[str]
    experiment_steps_running: int
    sample_size_accumulated: int
    true_effect_distribution: Dict[str, float]
    estimated_effect_distribution: Dict[str, float]
    confidence_progression: List[float]


@dataclass
class ApplicationState:
    app_id: str
    app_type: str
    demand: DemandState
    user_mix: UserMixState
    available_models: Dict[str, ModelVariantState]
    deployment: DeploymentState
    telemetry: TelemetryBuffer
    latent_risk: LatentRiskState
    experiment: ExperimentState


# ==============================================================================
# 3. RESOURCES AND GLOBAL LATENT WORLD
# ==============================================================================

@dataclass
class ResourceState:
    review_capacity_total: int
    review_capacity_remaining: int
    rollout_change_budget_total: int
    rollout_change_budget_remaining: int
    shadow_capacity_total: int
    shadow_capacity_remaining: int
    ops_fatigue_score: float


@dataclass
class ScheduledPerturbation:
    trigger_step: int
    perturbation_type: str  # "traffic_surge", "regulation_shift", etc.
    target_app: Optional[str]
    severity: float


@dataclass
class LatentWorldState:
    macro_traffic_regime: str
    market_sensitivity: float
    global_incident_visibility: float
    telemetry_reliability: float
    policy_enforcement_strictness: float
    random_event_schedule: List[ScheduledPerturbation]


@dataclass
class RewardTrackingState:
    business_score_cumulative: float
    safety_penalty_cumulative: float
    policy_penalty_cumulative: float
    fairness_penalty_cumulative: float
    stability_penalty_cumulative: float
    review_cost_cumulative: float
    invalid_action_count: int
    catastrophic_events_count: int


class GovernanceState(State):
    """
    Matches the openenv State struct to return public metadata via get_state()
    """
    episode_id: str
    step_count: int
    cumulative_incidents: dict
    cumulative_cost: float
    start_timestamp: float

# ==============================================================================
# 4. TOP-LEVEL INTERNAL ENVIRONMENT STATE
# ==============================================================================

@dataclass
class EnvironmentState:
    episode_meta: EpisodeMeta
    portfolio: PortfolioState
    applications: Dict[str, ApplicationState]
    resources: ResourceState
    world: LatentWorldState
    rewards: RewardTrackingState
