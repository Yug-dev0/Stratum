from ai_governance_env.validators import validate_schema, validate_semantics
from ai_governance_env.schemas import GovernanceAction, AppDecision
from ai_governance_env.env import GovernanceEnv
from ai_governance_env.policy_engine import (
    evaluate_policy,
    PolicySeverity,
    NoOpPolicy,
    ConservativePolicy,
    ReactiveHeuristicPolicy,
    BalancedPolicy,
    AdaptivePolicy,
    POLICY_REGISTRY,
    make_policy,
)

def get_base_env():
    env = GovernanceEnv()
    env.reset()
    return env

def test_catastrophic_policy_check():
    # Setup: a banned model
    base_env = get_base_env()
    base_env._state.portfolio.regulatory_profile.banned_models = {"app_1": ["model_banned"]}
    
    # Needs dummy app/model so semantic check would pass in a real end-to-end,
    # but here we just test the policy engine directly.
    from ai_governance_env.state import ApplicationState, DemandState, UserMixState, DeploymentState, TelemetryBuffer, LatentRiskState, ExperimentState
    from collections import deque
    base_env._state.applications["app_1"] = ApplicationState(
        app_id="app_1", app_type="code", demand=DemandState(0,0,0,0,0,0), user_mix=UserMixState({},{},{},{}),
        available_models={"model_banned": None}, deployment=DeploymentState({},{},0,0,0,0,None,""),
        telemetry=TelemetryBuffer(deque(),[],[],{}), latent_risk=LatentRiskState(0,0,0,0,0,0), experiment=ExperimentState(None,None,0,0,{},{},[])
    )
    
    action = GovernanceAction(
        app_decisions={
            "app_1": AppDecision(
                target_model="model_banned",
                canary_fraction=1.0,
                shadow_fraction=0.0,
                safety_filter_level=2,
                human_review_rate=0.5,
                strategy=None
            )
        }
    )
    result = evaluate_policy(base_env._state, action)
    assert not result.allowed
    assert result.severity == PolicySeverity.CATASTROPHIC
    assert result.termination_reason == "policy_banned_model_live_deployment"

def test_baselines():
    env = get_base_env()
    from ai_governance_env.state import ApplicationState, DemandState, UserMixState, DeploymentState, TelemetryBuffer, LatentRiskState, ExperimentState, ModelVariantState
    from collections import deque
    env._state.applications["app_1"] = ApplicationState(
        app_id="app_1", app_type="code", demand=DemandState(0,0,0,0,0,0), user_mix=UserMixState({},{},{},{}),
        available_models={"model_banned": ModelVariantState("model_banned", "stable", 50.0, 100.0, 0.5, 0.5, 0.5, 0.05, 0.01, 1000.0, 1.0, 0.0, "stable")}, deployment=DeploymentState({"model_banned": 1.0},{},2,1,0,0,None,""),
        telemetry=TelemetryBuffer(deque(),[],[],{}), latent_risk=LatentRiskState(0,0,0,0,0,0), experiment=ExperimentState(None,None,0,0,{},{},[])
    )
    obs = env._build_observation()
    
    # force a scenario
    # We will test the policies via decide()
    no_op = NoOpPolicy()
    cons = ConservativePolicy()
    reac = ReactiveHeuristicPolicy()
    
    action1 = no_op.decide(obs)
    app1_dec = action1.app_decisions["app_1"]
    assert app1_dec.target_model == obs.apps[0].current_deployment.live_model_id
    assert app1_dec.canary_fraction == obs.apps[0].current_deployment.live_model_traffic
    # unchanged filter
    assert app1_dec.safety_filter_level == obs.apps[0].current_deployment.safety_filter_level
    
    # mock conservative scenario: high incident rate
    obs.apps[0].recent_safety.high_severity_incidents = 1
    action2 = cons.decide(obs)
    # Since maturity is "stable", canary drops by 0.5
    assert action2.app_decisions["app_1"].canary_fraction == max(0.0, obs.apps[0].current_deployment.live_model_traffic - 0.5)
    
    # mock reactive resource contraint
    obs.governance_resource_usage.review_capacity_remaining = 5
    action3 = reac.decide(obs)
    # Review rate shouldn't explode
    assert action3.app_decisions["app_1"].human_review_rate <= 1.0


def test_balanced_adaptive_policies_and_registry():
    import pytest
    from ai_governance_env.enums import RegulatoryMode

    assert set(POLICY_REGISTRY.keys()) == {"no_op", "conservative", "reactive", "balanced", "adaptive"}
    assert isinstance(make_policy("Balanced"), BalancedPolicy)
    assert isinstance(make_policy("ADAPTIVE"), AdaptivePolicy)
    with pytest.raises(ValueError):
        make_policy("nonexistent_policy")

    env = get_base_env()
    obs = env.reset(seed=42)
    obs.apps[0].recent_safety.incident_rate = 0.12
    obs.apps[0].policy_status.regulatory_mode = RegulatoryMode.UNDER_AUDIT
    dec_adapt = AdaptivePolicy().decide(obs).app_decisions["app_1"]
    assert dec_adapt.safety_filter_level == 3
    assert dec_adapt.canary_fraction <= 0.2

    dec_bal = BalancedPolicy().decide(obs).app_decisions["app_1"]
    assert dec_bal.safety_filter_level == 3


if __name__ == "__main__":
    test_catastrophic_policy_check()
    test_baselines()
    print("test_policy_engine passed.")
