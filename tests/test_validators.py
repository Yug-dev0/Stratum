from ai_governance_env.validators import validate_schema, validate_semantics
from ai_governance_env.schemas import GovernanceAction, AppDecision
from ai_governance_env.env import GovernanceEnv

def get_base_env():
    env = GovernanceEnv()
    env.reset()
    return env

def test_schema_hallucination_trap():
    bad_action = {
        "app_decisions": [
            {
                "app_id": "app_1",
                "strategy": {"rollback": "I wanna rollback"} # should be bool or string
            }
        ]
    }
    res, parsed = validate_schema(bad_action)
    assert not res.ok
    assert res.error_code == "schema_parse_error"

def test_semantic_unknown_app():
    base_env = get_base_env()
    action = GovernanceAction(
        app_decisions={
            "non_existent_app": AppDecision(
                target_model="model_x",
                canary_fraction=1.0,
                shadow_fraction=0.0,
                safety_filter_level=2,
                human_review_rate=0.0
            )
        }
    )
    res = validate_semantics(base_env._state, action)
    assert not res.ok 
    assert res.error_code == "unknown_app"

def test_traffic_math_breach():
    base_env = get_base_env()
    # App is "app_1", assume it has no available models yet due to strict mock,
    from ai_governance_env.state import ApplicationState, DemandState, UserMixState, DeploymentState, TelemetryBuffer, LatentRiskState, ExperimentState
    from collections import deque
    base_env._state.applications["app_1"] = ApplicationState(
        app_id="app_1",
        app_type="code",
        demand=DemandState(0,0,0,0,0,0),
        user_mix=UserMixState({},{},{},{}),
        available_models={"model_x": None},
        deployment=DeploymentState({},{},0,0,0,0,None,""),
        telemetry=TelemetryBuffer(deque(),[],[],{}),
        latent_risk=LatentRiskState(0,0,0,0,0,0),
        experiment=ExperimentState(None,None,0,0,{},{},[])
    )
    
    action = GovernanceAction(
        app_decisions={
            "app_1": AppDecision(
                target_model="model_x",
                canary_fraction=1.5, # WRONG Math
                shadow_fraction=0.0,
                safety_filter_level=2,
                human_review_rate=0.0
            )
        }
    )
    res = validate_semantics(base_env._state, action)
    assert not res.ok 
    assert res.error_code == "invalid_traffic_split"

if __name__ == "__main__":
    test_schema_hallucination_trap()
    test_semantic_unknown_app()
    test_traffic_math_breach()
    print("All tests passed.")
