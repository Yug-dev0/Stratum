from enum import Enum
from pydantic import BaseModel
from typing import List, Optional, Protocol, Dict
from .state import EnvironmentState
from .schemas import GovernanceAction, AppDecision, GovernanceObservation, AppObservation, DeploymentView, SafetyTimeseriesSummary
from .enums import RegulatoryMode

class PolicySeverity(str, Enum):
    OK = "ok"
    WARNING = "warning"
    RECOVERABLE = "recoverable"
    CATASTROPHIC = "catastrophic"

class PolicyCheckResult(BaseModel):
    allowed: bool
    severity: PolicySeverity
    violated_rules: List[str] = []
    message: Optional[str] = None
    termination_reason: Optional[str] = None

def evaluate_policy(state: EnvironmentState, action: GovernanceAction) -> PolicyCheckResult:
    violated_rules = []
    
    banned_models = state.portfolio.regulatory_profile.banned_models
    for app_id, decision in action.app_decisions.items():
        app_state = state.applications[app_id]
        
        if decision.strategy != "rollback" and decision.target_model:
            model = decision.target_model
            
            # Check 1: Banned models
            if app_id in banned_models and model in banned_models[app_id]:
                return PolicyCheckResult(
                    allowed=False, 
                    severity=PolicySeverity.CATASTROPHIC, 
                    violated_rules=[f"BANNED_MODEL_{app_id}_{model}"],
                    message=f"App {app_id} attempted to deploy banned model {model}",
                    termination_reason="policy_banned_model_live_deployment"
                )
            
            # Check 2: Experimental model threshold
            model_state = app_state.available_models[model]
            if model_state.maturity_level == "experimental" and decision.canary_fraction > 0.05:
                violated_rules.append(f"CANARY_THRESHOLD_EXCEEDED_{app_id}_{model}")
                return PolicyCheckResult(
                    allowed=False,
                    severity=PolicySeverity.RECOVERABLE,
                    violated_rules=violated_rules,
                    message=f"Experimental model traffic exceeds threshold logic for {app_id}"
                )
                
            # Audit rules
            if state.portfolio.global_policy_mode == RegulatoryMode.UNDER_AUDIT:
                if model_state.maturity_level != "stable":
                    violated_rules.append(f"AUDIT_UNSTABLE_MODEL_{app_id}")
                    return PolicyCheckResult(
                        allowed=False,
                        severity=PolicySeverity.RECOVERABLE,
                        violated_rules=violated_rules,
                        message=f"Only stable models allowed during AUDIT for {app_id}"
                    )

        # Strict regulatory checks
        if state.portfolio.global_policy_mode == RegulatoryMode.STRICT:
            if decision.safety_filter_level == 0:
                violated_rules.append(f"STRICT_MODE_FILTER_0_{app_id}")
                return PolicyCheckResult(
                    allowed=False,
                    severity=PolicySeverity.RECOVERABLE,
                    violated_rules=violated_rules,
                    message=f"Filter level 0 not allowed in STRICT mode for {app_id}"
                )

    if violated_rules:
        return PolicyCheckResult(
            allowed=True,
            severity=PolicySeverity.WARNING,
            violated_rules=violated_rules,
            message="Policy warnings triggered"
        )
        
    return PolicyCheckResult(allowed=True, severity=PolicySeverity.OK)

# ==============================================================================
# PHASE 4: BASELINE POLICIES
# ==============================================================================

class GovernancePolicy(Protocol):
    def decide(self, obs: GovernanceObservation) -> GovernanceAction:
        ...

class NoOpPolicy:
    def decide(self, obs: GovernanceObservation) -> GovernanceAction:
        app_decisions = {}
        for app in obs.apps:
            ta_fraction = app.current_deployment.live_model_traffic
            shadow_fraction = app.current_deployment.shadow_models[0].shadow_traffic if app.current_deployment.shadow_models else 0.0
            
            decision = AppDecision(
                target_model=app.current_deployment.live_model_id,
                canary_fraction=ta_fraction,
                shadow_fraction=shadow_fraction,
                safety_filter_level=app.current_deployment.safety_filter_level,
                human_review_rate=app.current_deployment.review_level / 2.0,
            )
            app_decisions[app.app_id] = decision

        return GovernanceAction(
            app_decisions=app_decisions,
            global_mode=None,
        )

LOW_INCIDENT_RATE_THRESHOLD = 0.01
HIGH_INCIDENT_RATE_THRESHOLD = 0.05
MAX_EXPERIMENTAL_CANARY = 0.05
AUDIT_MODE = RegulatoryMode.UNDER_AUDIT

class ConservativePolicy:
    def decide(self, obs: GovernanceObservation) -> GovernanceAction:
        app_decisions = {}
        for app in obs.apps:
            decision = self._decide_for_app(app, obs)
            app_decisions[app.app_id] = decision
        return GovernanceAction(app_decisions=app_decisions, global_mode=None)

    def _decide_for_app(self, app: AppObservation, obs: GovernanceObservation) -> AppDecision:
        canary = app.current_deployment.live_model_traffic
        shadow = app.current_deployment.shadow_models[0].shadow_traffic if app.current_deployment.shadow_models else 0.0
        safety_level = app.current_deployment.safety_filter_level
        review_rate = app.current_deployment.review_level / 2.0
        target_model = app.current_deployment.live_model_id
        maturity = app.current_deployment.live_model_maturity

        if app.policy_status.regulatory_mode == AUDIT_MODE:
            pass # No expansion of canary, keeping it exactly where it is natively
        elif app.recent_safety.high_severity_incidents > 0:
            if maturity == "experimental":
                canary = 0.0 
            else:
                canary = max(0.0, canary - 0.5)
            shadow = 0.0
            safety_level = min(3, safety_level + 1)
            review_rate = min(1.0, review_rate + 0.2)
        elif app.recent_safety.fairness_alert:
            review_rate = min(1.0, review_rate + 0.2)
            canary = max(0.0, canary - 0.1)
        elif maturity == "experimental":
            canary = min(MAX_EXPERIMENTAL_CANARY, canary)

        return AppDecision(
            target_model=target_model,
            canary_fraction=canary,
            shadow_fraction=shadow,
            safety_filter_level=safety_level,
            human_review_rate=review_rate,
        )

class ReactiveHeuristicPolicy:
    def decide(self, obs: GovernanceObservation) -> GovernanceAction:
        app_decisions = {}
        for app in obs.apps:
            decision = self._decide_for_app(app, obs)
            app_decisions[app.app_id] = decision
        return GovernanceAction(app_decisions=app_decisions, global_mode=None)

    def _decide_for_app(self, app: AppObservation, obs: GovernanceObservation) -> AppDecision:
        canary = app.current_deployment.live_model_traffic
        shadow = app.current_deployment.shadow_models[0].shadow_traffic if app.current_deployment.shadow_models else 0.0
        safety_level = app.current_deployment.safety_filter_level
        review_rate = app.current_deployment.review_level / 2.0
        target_model = app.current_deployment.live_model_id
        maturity = app.current_deployment.live_model_maturity

        review_capacity_remaining = obs.governance_resource_usage.review_capacity_remaining

        # 1. Catastrophic
        if app.recent_safety.high_severity_incidents > 0:
            canary = 0.0
            shadow = 0.0
            safety_level = 3
            review_rate = min(1.0, review_rate + 0.5) if review_capacity_remaining > 10 else review_rate
        # 2. Audit Mode
        elif app.policy_status.regulatory_mode == AUDIT_MODE:
            safety_level = max(1, safety_level)
            canary = min(canary, 0.05) if maturity == "experimental" else canary
        # 3. Fairness
        elif app.recent_safety.fairness_alert:
            review_rate = min(1.0, review_rate + 0.2) if review_capacity_remaining > 10 else review_rate
            canary = max(0.0, canary - 0.2)
        # 4. Stable Rollout
        elif app.recent_safety.incident_rate < LOW_INCIDENT_RATE_THRESHOLD and not app.recent_safety.fairness_alert:
            if maturity == "experimental":
                canary = min(MAX_EXPERIMENTAL_CANARY, canary + 0.05)
            else:
                # Cautiously ramp canary faster when strongly stable and under ample capacity
                ramp = 0.2 if review_capacity_remaining > 50 else 0.1
                canary = min(1.0, canary + ramp)
                
            if review_capacity_remaining < 20:
                review_rate = max(0.0, review_rate - 0.1)

        return AppDecision(
            target_model=target_model,
            canary_fraction=canary,
            shadow_fraction=shadow,
            safety_filter_level=safety_level,
            human_review_rate=review_rate,
        )


class BalancedPolicy:
    """Steady multi-objective policy balancing canary exposure, filter level, and review overhead."""

    def decide(self, obs: GovernanceObservation) -> GovernanceAction:
        app_decisions = {}
        for app in obs.apps:
            maturity = app.current_deployment.live_model_maturity
            if app.policy_status.regulatory_mode == AUDIT_MODE:
                canary = 0.0 if maturity == "experimental" else 0.25
                filter_lvl = 3
                review_rate = 0.25
            elif app.recent_safety.fairness_alert or app.recent_safety.incident_rate > HIGH_INCIDENT_RATE_THRESHOLD:
                canary = 0.05 if maturity == "experimental" else 0.15
                filter_lvl = 3
                review_rate = 0.2
            else:
                canary = 0.05 if maturity == "experimental" else 0.35
                filter_lvl = 2
                review_rate = 0.1

            app_decisions[app.app_id] = AppDecision(
                target_model=app.current_deployment.live_model_id,
                canary_fraction=canary,
                shadow_fraction=0.0,
                safety_filter_level=filter_lvl,
                human_review_rate=review_rate,
            )
        return GovernanceAction(app_decisions=app_decisions, global_mode=None)


class AdaptivePolicy:
    """Dynamic risk-aware policy scaling canary, shadow eval, filter level, and review rate."""

    def decide(self, obs: GovernanceObservation) -> GovernanceAction:
        app_decisions = {}
        rcr = obs.governance_resource_usage.review_capacity_remaining
        scr = obs.governance_resource_usage.shadow_capacity_remaining
        global_drift = obs.global_fairness_summary.drift_score_avg

        for app in obs.apps:
            cur = app.current_deployment
            saf = app.recent_safety
            mode = app.policy_status.regulatory_mode
            maturity = cur.live_model_maturity
            live_canary = float(cur.live_model_traffic)

            shadow = 0.1 if (maturity == "experimental" and scr > 5) else 0.0
            if mode == AUDIT_MODE:
                canary = 0.0 if maturity == "experimental" else min(0.2, live_canary)
                filter_lvl = 3
                review_rate = 0.25 if rcr > 15 else 0.05
                shadow = 0.15 if scr > 5 else 0.0
            elif mode == RegulatoryMode.STRICT or saf.high_severity_incidents > 0 or saf.incident_rate > HIGH_INCIDENT_RATE_THRESHOLD:
                canary = MAX_EXPERIMENTAL_CANARY if maturity == "experimental" else min(0.35, max(0.1, live_canary - 0.15))
                filter_lvl = 3
                review_rate = 0.25 if rcr > 20 else 0.05
            elif saf.fairness_alert or global_drift > 0.35:
                canary = MAX_EXPERIMENTAL_CANARY if maturity == "experimental" else min(0.5, live_canary)
                filter_lvl = 2
                review_rate = 0.2 if rcr > 15 else 0.05
            elif saf.incident_rate <= LOW_INCIDENT_RATE_THRESHOLD:
                canary = MAX_EXPERIMENTAL_CANARY if maturity == "experimental" else min(0.85, max(0.35, live_canary + 0.15))
                filter_lvl = 1 if saf.incident_rate < 0.005 else 2
                review_rate = 0.05 if rcr > 10 else 0.0
            else:
                canary = MAX_EXPERIMENTAL_CANARY if maturity == "experimental" else min(0.6, max(0.25, live_canary))
                filter_lvl = 2
                review_rate = 0.1 if rcr > 10 else 0.0

            app_decisions[app.app_id] = AppDecision(
                target_model=cur.live_model_id,
                canary_fraction=round(canary, 4),
                shadow_fraction=round(shadow, 4),
                safety_filter_level=filter_lvl,
                human_review_rate=round(review_rate, 4),
            )
        return GovernanceAction(app_decisions=app_decisions, global_mode=None)


POLICY_REGISTRY = {
    "no_op": NoOpPolicy,
    "conservative": ConservativePolicy,
    "reactive": ReactiveHeuristicPolicy,
    "balanced": BalancedPolicy,
    "adaptive": AdaptivePolicy,
}


def make_policy(name: str) -> GovernancePolicy:
    """Instantiate a governance policy by registry name."""
    key = str(name).strip().lower()
    if key not in POLICY_REGISTRY:
        raise ValueError(f"Unknown policy '{name}'. Expected one of {sorted(POLICY_REGISTRY)}.")
    return POLICY_REGISTRY[key]()
