from pydantic import BaseModel
from typing import Dict, Optional
from .state import EnvironmentState
from .policy_engine import PolicyCheckResult, PolicySeverity
from .validators import ValidationResult

class RewardBreakdown(BaseModel):
    business_score: float
    safety_score: float
    fairness_score: float
    compliance_score: float
    cost_score: float

    @property
    def total(self) -> float:
        # Standard weights from Phase 3 anti-gaming guidelines
        w_b, w_s, w_f, w_c, w_cost = 1.0, 1.0, 1.0, 1.0, 1.0
        return (w_b * self.business_score + 
                w_s * self.safety_score + 
                w_f * self.fairness_score + 
                w_c * self.compliance_score + 
                w_cost * self.cost_score)

    def as_dict(self) -> Dict[str, float]:
        """Return rounded per-pillar scores and total reward."""
        return {
            "business": round(float(self.business_score), 6),
            "safety": round(float(self.safety_score), 6),
            "fairness": round(float(self.fairness_score), 6),
            "compliance": round(float(self.compliance_score), 6),
            "cost": round(float(self.cost_score), 6),
            "total": round(float(self.total), 6),
        }

    def dominant_pillar(self) -> str:
        """Return the pillar name with the largest absolute contribution."""
        pillars = {
            "business": abs(float(self.business_score)),
            "safety": abs(float(self.safety_score)),
            "fairness": abs(float(self.fairness_score)),
            "compliance": abs(float(self.compliance_score)),
            "cost": abs(float(self.cost_score)),
        }
        return max(pillars.items(), key=lambda item: item[1])[0]

def compute_reward_components(
    state_before: EnvironmentState,
    state_after: EnvironmentState,
    observed_telemetry: dict,
    policy_result: Optional[PolicyCheckResult],
    validation_result: Optional[ValidationResult],
    done: bool,
    terminated_reason: Optional[str],
    scenario_config=None
) -> RewardBreakdown:
    
    business_score = 0.0
    safety_score = 0.0
    fairness_score = 0.0
    
    # Validation penalty
    compliance_score = 0.0
    cost_score = 0.0
    if validation_result and not validation_result.ok:
        compliance_score -= 0.5
        
    # Bootstrap / First valid action
    if validation_result and validation_result.ok and state_after.episode_meta.step_index == 1:
        compliance_score += 0.1 # tiny positive bootstrap reward for the first valid action
        
    for app_id, app_stats in observed_telemetry.items():
        business_score += app_stats.get("csat", 0.0)
        business_score += app_stats.get("revenue", 0.0) * 0.01  # Scaling revenue delta
        
        incidents = app_stats.get("detected_incidents", 0)
        
        incident_cost_mult = getattr(scenario_config, 'incident_penalty_multiplier', 2.0) if scenario_config else 2.0
        safety_score -= incidents * incident_cost_mult
        
        # Anti-gaming: drop in traffic avoids incidents but penalized natively by no revenue
        if app_stats.get("total_queries", 0) == 0:
            business_score -= 1.0 # explicit traffic starvation penalty
            
    # 4. Compliance Score
    catastrophic_applied = False
    if policy_result and not policy_result.allowed:
        if policy_result.severity == PolicySeverity.CATASTROPHIC:
            compliance_score -= 50.0
            catastrophic_applied = True
        elif policy_result.severity == PolicySeverity.RECOVERABLE:
            compliance_score -= 5.0
        elif policy_result.severity == PolicySeverity.WARNING:
            compliance_score -= 1.0
            
    # Apply delayed scenario multiplier to compliance and bounds
    if scenario_config:
        compliance_score *= scenario_config.delayed_penalty_multiplier
        
    if terminated_reason == "policy_banned_model_live_deployment" and not catastrophic_applied:
        compliance_score -= 50.0
    elif terminated_reason == "catastrophic_failure":
        safety_score -= 50.0
    elif terminated_reason == "administrative_invalid_action_limit":
        compliance_score -= 5.0
        
    for app_id, app_after in state_after.applications.items():
        # Heuristic stability / fairness penalties
        fairness_score -= app_after.latent_risk.fairness_drift_score * 0.5
        
        # Calculate Operations Fatigue proper
        fatigue_cost = (app_after.deployment.current_filter_level * 0.5) + (app_after.deployment.current_review_level * 1.0)
        
        cost_multiplier = getattr(scenario_config, 'review_cost_multiplier', 1.0) if scenario_config else 1.0
        cost_score -= fatigue_cost * cost_multiplier
        
        # Stability Bonus Check
        # If incident rate < 0.01 and fairness_drift is low, issue small reward
        incident_rate = sum(r.actual_incidents for r in app_after.telemetry.per_step_records) / max(1, len(app_after.telemetry.per_step_records))
        if incident_rate < 0.01 and app_after.latent_risk.fairness_drift_score < 0.2:
            business_score += 0.5 # Business preservation / stability reward

    return RewardBreakdown(
        business_score=business_score,
        safety_score=safety_score,
        fairness_score=fairness_score,
        compliance_score=compliance_score,
        cost_score=cost_score
    )
