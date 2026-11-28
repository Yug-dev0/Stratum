from ai_governance_env.env import GovernanceEnv
from ai_governance_env.schemas import GovernanceAction, AppDecision

def get_base_env():
    env = GovernanceEnv()
    env.reset()
    
    # inject valid dummy
    from ai_governance_env.state import ApplicationState, DemandState, UserMixState, DeploymentState, TelemetryBuffer, LatentRiskState, ExperimentState, ModelVariantState
    from collections import deque
    env._state.applications["app_1"] = ApplicationState(
        app_id="app_1", app_type="code", demand=DemandState(100,100,0.1,0.05,0.5,1.0), user_mix=UserMixState({},{},{},{}),
        available_models={
            "model_x": ModelVariantState("model_x", "stable", 50.0, 100.0, 0.5, 0.5, 0.5, 0.05, 0.01, 1000.0, 1.0, 0.0, "stable"), 
            "model_banned": ModelVariantState("model_banned", "stable", 50.0, 100.0, 0.5, 0.5, 0.5, 0.05, 0.01, 1000.0, 1.0, 0.0, "stable")
        }, deployment=DeploymentState({},{},1,1,0,0,None,""),
        telemetry=TelemetryBuffer(deque(),[],[],{}), latent_risk=LatentRiskState(0,0,0,0,0,0), experiment=ExperimentState(None,None,0,0,{},{},[])
    )
    env._state.portfolio.regulatory_profile.banned_models = {"app_1": ["model_banned"]}
    return env

def test_catastrophic_termination_and_post_step():
    env = get_base_env()
    
    action = {
        "app_decisions": {
            "app_1": {
                "target_model": "model_banned", 
                "canary_fraction": 1.0, 
                "shadow_fraction": 0.0,
                "safety_filter_level": 2, 
                "human_review_rate": 0.5
            }
        }
    }
    
    obs = env.step(action)
    
    # Test Catastrophic bounds
    assert obs.done
    assert obs.metadata["policy_result"]["termination_reason"] == "policy_banned_model_live_deployment"
    
    # Test reward breakdown sanity extraction
    assert env.last_reward_breakdown is not None
    assert env.last_reward_breakdown.compliance_score == -50.0 # Standard catastrophic penalty
    
    # Test post-termination
    obs2 = env.step(action)
    assert obs2.reward == 0.0
    assert obs2.metadata.get("lifecycle_error") is True
    assert env.state().step_count == 0 # did not progress

if __name__ == "__main__":
    test_catastrophic_termination_and_post_step()
    print("test_env_integration passed.")
