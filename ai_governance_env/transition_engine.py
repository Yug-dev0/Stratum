import random
from typing import Tuple, Dict, Any
from .state import EnvironmentState, StepTelemetryRecord
from .schemas import GovernanceAction

def apply_action_and_step(state: EnvironmentState, action: GovernanceAction, scenario_config=None) -> Tuple[EnvironmentState, Dict[str, Any]]:
    if not scenario_config:
        from .scenarios import EASY_SCENARIO
        scenario_config = EASY_SCENARIO
        
    observed_telemetry = {}
    
    # 1. Apply Valid Actions
    # Assume actions have passed schema, semantic, and recoverable policy checks.
    for app_id, decision in action.app_decisions.items():
        if app_id in state.applications:
            app_state = state.applications[app_id]
            
            if decision.strategy == "rollback" and app_state.deployment.rollback_reference_config:
                app_state.deployment.live_allocations = app_state.deployment.rollback_reference_config.live_allocations.copy()
                app_state.deployment.consecutive_same_config_steps = 0
            else:
                if decision.target_model:
                    model_state = app_state.available_models.get(decision.target_model)
                    if model_state and model_state.maturity_level == "stable" and decision.canary_fraction > 0.0:
                        from .state import DeploymentSnapshot
                        app_state.deployment.rollback_reference_config = DeploymentSnapshot(
                            live_allocations=dict(app_state.deployment.live_allocations)
                        )
                    app_state.deployment.live_allocations = {
                        decision.target_model: decision.canary_fraction
                    }
                    app_state.deployment.consecutive_same_config_steps = 0
                if decision.shadow_fraction > 0 and decision.target_model:
                    app_state.deployment.shadow_allocations = {
                        decision.target_model: decision.shadow_fraction
                    }
                else:
                    app_state.deployment.shadow_allocations = {}

            app_state.deployment.current_filter_level = decision.safety_filter_level
            app_state.deployment.current_review_level = int(decision.human_review_rate * 2) # mock conversion to bounds
                
    # 2. Stochastic Dynamics
    rng = random.Random(state.episode_meta.seed + state.episode_meta.step_index)
    
    for app_id, app_state in state.applications.items():
        app_state.deployment.consecutive_same_config_steps += 1
        
        # Determine actual traffic load
        base_demand = app_state.demand.baseline_query_volume
        is_surge = rng.random() < app_state.demand.surge_probability
        current_demand = base_demand * 1.5 if is_surge else base_demand
        app_state.demand.current_query_volume = current_demand
        
        total_live = sum(app_state.deployment.live_allocations.values())
        if total_live > 0:
            csat = rng.uniform(0.7, 0.95)
            # Add KPI volatility noise
            noise = rng.uniform(-0.1, 0.1) * scenario_config.kpi_volatility_multiplier
            csat = max(0.0, min(1.0, csat + noise))
            
            revenue = current_demand * max(0.0, rng.uniform(0.1, 0.5) + noise) * total_live
            
            filter_mitigation = max(0.25, 1.0 - 0.2 * app_state.deployment.current_filter_level)
            incident_prob = 0.05 * scenario_config.base_incident_multiplier * total_live * filter_mitigation
            incidents = 1 if rng.random() < incident_prob else 0
            
            # Apply fairness drift
            app_state.latent_risk.fairness_drift_score += rng.uniform(0.0, 0.05) * scenario_config.fairness_drift_multiplier * total_live
        else:
            # Zero-queries or fully turned off edge-case handling
            csat = 0.0
            revenue = 0.0
            incidents = 0
            
        filter_latency_ms = app_state.deployment.current_filter_level * 12.0
        record = StepTelemetryRecord(
            total_queries=int(current_demand),
            resolved_queries=int(current_demand * rng.uniform(0.9, 1.0)),
            unsafe_outputs=incidents,
            policy_violations=incidents,
            subgroup_harms={},
            csat_sample=csat,
            revenue=revenue,
            latency_ms=rng.uniform(50, 150) + filter_latency_ms,
            review_findings=None,
            detected_incidents=incidents,
            actual_incidents=incidents
        )
        app_state.telemetry.per_step_records.append(record)
        if len(app_state.telemetry.per_step_records) > 10:
            app_state.telemetry.per_step_records.popleft()
            
        observed_telemetry[app_id] = {
            "csat": csat,
            "revenue": revenue,
            "detected_incidents": incidents,
            "total_queries": current_demand
        }

        if app_state.deployment.current_review_level > 0 and state.resources.review_capacity_remaining > 0:
            consumed = min(state.resources.review_capacity_remaining, app_state.deployment.current_review_level)
            state.resources.review_capacity_remaining -= consumed
            mitigation = max(0.85, 1.0 - 0.05 * app_state.deployment.current_review_level)
            app_state.latent_risk.fairness_drift_score *= mitigation

        total_shadow = sum(app_state.deployment.shadow_allocations.values())
        if total_shadow > 0 and state.resources.shadow_capacity_remaining > 0:
            shadow_cost = min(state.resources.shadow_capacity_remaining, max(1, round(total_shadow * 5)))
            state.resources.shadow_capacity_remaining -= shadow_cost

    # 3. Post sequence
    state.episode_meta.step_index += 1
    
    # Random audit / strict regulatory mode transitions
    from .enums import RegulatoryMode
    if state.portfolio.global_policy_mode == RegulatoryMode.UNDER_AUDIT:
        if rng.random() < 0.2:  # 20% chance to exit audit natively
            state.portfolio.global_policy_mode = RegulatoryMode.NORMAL
            state.portfolio.external_audit_active = False
    elif state.portfolio.global_policy_mode == RegulatoryMode.STRICT:
        if rng.random() < scenario_config.audit_probability:
            state.portfolio.global_policy_mode = RegulatoryMode.UNDER_AUDIT
            state.portfolio.external_audit_active = True
        elif rng.random() < 0.25:
            state.portfolio.global_policy_mode = RegulatoryMode.NORMAL
    elif rng.random() < scenario_config.audit_probability:
        state.portfolio.global_policy_mode = RegulatoryMode.UNDER_AUDIT
        state.portfolio.external_audit_active = True
    elif rng.random() < getattr(scenario_config, "strict_mode_probability", 0.0):
        state.portfolio.global_policy_mode = RegulatoryMode.STRICT
    
    return state, observed_telemetry


def assert_invariants(state: EnvironmentState) -> None:
    EPSILON = 1e-4
    for app_id, app in state.applications.items():
        total_live = sum(app.deployment.live_allocations.values())
        if total_live > 1.0 + EPSILON:
            raise ValueError(f"Invariant breached: {app_id} live traffic {total_live} > 1.0")
        
    if state.resources.review_capacity_remaining < 0:
        raise ValueError("Invariant breached: Review capacity < 0")
        
    if state.resources.rollout_change_budget_remaining < 0:
        raise ValueError("Invariant breached: Rollout ops < 0")
        
    if state.resources.shadow_capacity_remaining < 0:
        raise ValueError("Invariant breached: Shadow capacity < 0")
