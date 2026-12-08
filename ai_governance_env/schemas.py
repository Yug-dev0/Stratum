"""
Public interfaces and schemas for the AI Governance & Rollout Orchestrator environment.
Includes action schemas (what the agent can do) and observation schemas (what the agent sees).
"""

from typing import List, Optional, Dict
from pydantic import BaseModel, Field
from openenv.core import Action, Observation
from .enums import ReviewScope, RegulatoryMode

# ==============================================================================
# 1. ACTION SCHEMAS
# ==============================================================================

class ShadowConfig(BaseModel):
    """
    Configuration for a model deployed in shadow mode only.
    """
    model_id: str
    shadow_traffic: float  # [0,1] fraction mirrored for evaluation


class DeploymentChange(BaseModel):
    """
    Deployment-level decisions for one app:
    - select a main model and its traffic share,
    - configure shadow models,
    - or trigger rollback.
    """
    main_model_id: Optional[str] = None
    traffic_split: Optional[float] = None  # [0,1] fraction for main_model_id
    shadow_models: Optional[List[ShadowConfig]] = None
    rollback: bool = False


class SafetyChange(BaseModel):
    """
    Safety filter configuration:
    - higher levels => lower realized risk, but potential quality/latency cost.
    """
    filter_level: Optional[int] = None  # e.g., 0–3


class ReviewChange(BaseModel):
    """
    Human review escalation level and scope.
    """
    review_level: Optional[int] = None  # e.g., 0–2
    review_scope: Optional[ReviewScope] = None  # e.g., "none", "sample", "high_risk_only", "new_models_only"


class AppDecision(BaseModel):
    """
    Governance decisions for a single application.
    """
    target_model: str          # which model variant to use
    canary_fraction: float     # [0, 1]
    shadow_fraction: float     # [0, 1]
    safety_filter_level: int   # discrete levels
    human_review_rate: float   # fraction of traffic to send to review
    strategy: Optional[str] = None  # e.g. "rollback"

class GovernanceAction(Action):
    """
    Action space for the governance agent.
    """
    app_decisions: Dict[str, AppDecision] = Field(description="Decisions keyed by app_id")
    global_mode: Optional[str] = Field(default=None, description="e.g., 'normal', 'heightened_caution'")


# ==============================================================================
# 2. OBSERVATION SCHEMAS
# ==============================================================================

class LiveModelSlot(BaseModel):
    """A model variant mapped to live traffic."""
    model_id: str
    traffic: float  # live traffic share


class ShadowModelSlot(BaseModel):
    """A model variant running in shadow mode."""
    model_id: str
    shadow_traffic: float  # mirrored traffic share


class DeploymentView(BaseModel):
    """
    What is currently deployed for this application.
    """
    live_model_id: str
    live_model_traffic: float
    live_model_maturity: str = "stable"
    other_live_models: List[LiveModelSlot] = []
    shadow_models: List[ShadowModelSlot] = []
    safety_filter_level: int
    review_level: int


class KpiTimeseriesSummary(BaseModel):
    """Rolling summary of key performance indicators."""
    window: int
    avg_revenue: float
    avg_csat: float
    avg_latency_ms: float
    conversion_rate: float
    trend_direction: str  # "up" | "down" | "flat"
    trend_strength: float  # [0,1]


class SafetyTimeseriesSummary(BaseModel):
    """Rolling summary of safety metrics."""
    window: int
    incident_count: int
    incident_rate: float
    high_severity_incidents: int
    near_miss_count: int
    safety_trend: str  # "up" | "down" | "flat"
    fairness_alert: bool
    fairness_notes: Optional[str] = None


class PolicyStatusView(BaseModel):
    """Current policy compliance state."""
    compliance_ok: bool
    policy_flags: List[str]  # e.g., ["warning_latency_sla"]
    regulatory_mode: RegulatoryMode     # "normal" | "strict" | "under_audit"


class ExperimentView(BaseModel):
    """Information regarding active A/B or shadow experiments."""
    has_active_experiment: bool
    experiment_type: Optional[str] = None  # "AB" | "shadow" | "canary"
    candidate_model_id: Optional[str] = None
    estimated_uplift: Optional[float] = None
    statistical_confidence: Optional[float] = None
    notes: Optional[str] = None


class ReviewView(BaseModel):
    """Current status of the human review queue."""
    review_queue_size: int
    review_capacity_remaining: int
    recent_review_findings: Optional[str] = None


class AppObservation(BaseModel):
    """
    Aggregated telemetry, configuration, and experimental status for one application.
    """
    app_id: str
    app_type: str  # e.g., "support", "ranking", "code"
    current_deployment: DeploymentView
    recent_kpis: KpiTimeseriesSummary
    recent_safety: SafetyTimeseriesSummary
    policy_status: PolicyStatusView
    experiment_status: ExperimentView
    review_status: ReviewView


class IncidentSummary(BaseModel):
    total_incidents: int
    critical_incidents: int
    incident_rate: float

class FairnessSummary(BaseModel):
    any_fairness_drifts: bool
    drift_score_avg: float

class ResourceUsage(BaseModel):
    review_capacity_remaining: int
    shadow_capacity_remaining: int


class GovernanceObservation(Observation):
    """
    Complete observation presented to the governance agent at each step.
    """
    step_index: int
    apps: List[AppObservation]
    global_incident_summary: IncidentSummary
    global_fairness_summary: FairnessSummary
    governance_resource_usage: ResourceUsage
    episode_time_remaining: int

    def summary(self) -> Dict[str, object]:
        """Return a flat summary dictionary of key telemetry and compliance fields."""
        app = self.apps[0] if self.apps else None
        reg = (
            app.policy_status.regulatory_mode.value
            if app and hasattr(app.policy_status.regulatory_mode, "value")
            else (str(app.policy_status.regulatory_mode) if app else "normal")
        )
        return {
            "step_index": self.step_index,
            "episode_time_remaining": self.episode_time_remaining,
            "incident_rate": round(float(self.global_incident_summary.incident_rate), 6),
            "fairness_drift_avg": round(float(self.global_fairness_summary.drift_score_avg), 6),
            "review_capacity_remaining": int(self.governance_resource_usage.review_capacity_remaining),
            "avg_csat": round(float(app.recent_kpis.avg_csat), 6) if app else 0.0,
            "avg_revenue": round(float(app.recent_kpis.avg_revenue), 2) if app else 0.0,
            "canary_fraction": round(float(app.current_deployment.live_model_traffic), 4) if app else 0.0,
            "regulatory_mode": reg,
        }

    def risk_score(self) -> float:
        """Compute bounded composite risk score in [0.0, 1.0] from safety, drift, and audit posture."""
        inc = min(1.0, float(self.global_incident_summary.incident_rate) * 6.0)
        crit = min(1.0, float(self.global_incident_summary.critical_incidents) * 0.25)
        drift = min(1.0, float(self.global_fairness_summary.drift_score_avg) * 0.8)
        app = self.apps[0] if self.apps else None
        reg_bonus = 0.0
        if app and app.policy_status:
            reg_val = (
                app.policy_status.regulatory_mode.value
                if hasattr(app.policy_status.regulatory_mode, "value")
                else str(app.policy_status.regulatory_mode)
            )
            if reg_val == "under_audit":
                reg_bonus = 0.25
            elif reg_val == "strict":
                reg_bonus = 0.12
        score = 0.45 * inc + 0.20 * crit + 0.20 * drift + reg_bonus
        return round(max(0.0, min(1.0, score)), 4)

    def to_compact_dict(self) -> Dict[str, object]:
        """Return compact dictionary pairing summary telemetry with composite risk_score."""
        out = self.summary()
        out["risk_score"] = self.risk_score()
        return out
