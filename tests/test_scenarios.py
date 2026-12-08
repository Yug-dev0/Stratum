from ai_governance_env.env import GovernanceEnv
from ai_governance_env.scenarios import SCENARIOS, get_scenario

def test_invalid_difficulty():
    try:
        GovernanceEnv(difficulty="impossible_mode")
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "Unknown difficulty" in str(e)

def test_scenario_resolution():
    env_easy = GovernanceEnv(difficulty="easy")
    env_hard = GovernanceEnv(difficulty="hard")
    
    assert env_easy._scenario_config.name == "easy"
    assert env_hard._scenario_config.name == "hard"
    
def test_capacity_scaling_in_reset():
    env_easy = GovernanceEnv(difficulty="easy")
    obs_easy = env_easy.reset()
    
    env_hard = GovernanceEnv(difficulty="hard")
    obs_hard = env_hard.reset()
    
    # Assert Hard limits capacities
    assert obs_hard.governance_resource_usage.review_capacity_remaining < obs_easy.governance_resource_usage.review_capacity_remaining
    assert env_hard._scenario_config.base_incident_multiplier > env_easy._scenario_config.base_incident_multiplier

def test_baseline_compatibility_on_hard():
    env = GovernanceEnv(difficulty="hard")
    obs = env.reset(seed=42)
    
    # Try no-op
    obs = env.run_policy_step("no_op")
    assert obs.metadata.get("difficulty") == "hard"
    assert obs.done is False or obs.done is True
    
    # Try conservative
    env.reset(seed=42)
    obs = env.run_policy_step("conservative")
    assert obs.metadata.get("difficulty") == "hard"
    
def test_prompt_serialization_includes_difficulty():
    env = GovernanceEnv(difficulty="medium")
    obs = env.reset()
    from ai_governance_env.prompting import serialize_observation
    
    text = serialize_observation(obs)
    assert "difficulty: medium" in text


def test_get_scenario_and_summary():
    import pytest

    cfg = get_scenario("HARD")
    assert cfg.name == "hard"
    summary = cfg.summary()
    assert summary["review_capacity_limit"] == 80
    assert summary["base_incident_multiplier"] == 2.5

    with pytest.raises(ValueError, match="Unknown difficulty"):
        get_scenario("invalid_tier")

if __name__ == "__main__":
    test_invalid_difficulty()
    test_scenario_resolution()
    test_capacity_scaling_in_reset()
    test_baseline_compatibility_on_hard()
    test_prompt_serialization_includes_difficulty()
    print("All scenario tests passed!")
