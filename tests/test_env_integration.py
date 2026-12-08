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


def test_three_strike_invalid_schema_terminates_and_reset_recovers():
    env = GovernanceEnv(difficulty="easy")
    env.reset(seed=10)
    bad = {"app_decisions": "not-a-dict"}

    o1 = env.step(bad)
    o2 = env.step(bad)
    assert not o1.done and not o2.done
    o3 = env.step(bad)
    assert o3.done
    assert env.last_reward_breakdown is not None

    env.reset(seed=10)
    assert env.last_reward_breakdown is None
    ok = env.run_policy_step("balanced")
    assert not ok.done
    assert ok.step_index == 1


def test_balanced_policy_completes_full_easy_episode():
    env = GovernanceEnv(difficulty="easy")
    env.reset(seed=42)
    steps = 0
    done = False
    while not done:
        obs = env.run_policy_step("balanced")
        steps += 1
        done = obs.done
    assert steps == 100
    assert env._state.episode_meta.termination_reason == "max_steps_reached"


def test_context_manager_replay_actions_and_shadow_capacity_deduction():
    act = {
        "app_decisions": {
            "app_1": {
                "target_model": "model_a",
                "canary_fraction": 0.4,
                "shadow_fraction": 0.2,
                "safety_filter_level": 2,
                "human_review_rate": 0.5,
            }
        }
    }
    with GovernanceEnv(difficulty="easy") as env:
        traj = env.replay_actions([act, act, act], seed=42)
        assert len(traj) == 3
        assert traj[-1].step_index == 3
        assert traj[-1].governance_resource_usage.shadow_capacity_remaining < 50
        assert traj[-1].governance_resource_usage.review_capacity_remaining < 150
    assert env._state is None

if __name__ == "__main__":
    test_catastrophic_termination_and_post_step()
    print("test_env_integration passed.")
