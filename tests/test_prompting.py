from ai_governance_env.env import GovernanceEnv
from ai_governance_env.schemas import GovernanceAction, AppDecision
from ai_governance_env.prompting import (
    serialize_observation, 
    build_governance_prompt, 
    extract_json_object, 
    parse_action_with_fallback,
    parse_action_with_diagnostics,
    validate_action_against_observation
)

def get_base_env():
    env = GovernanceEnv()
    return env

def test_serialize_observation_normal():
    base_env = get_base_env()
    obs = base_env.reset()
    text = serialize_observation(obs)
    
    assert "step_index: 0" in text
    assert "app_id: app_1" in text
    assert "live_model_maturity:" in text
    assert "incident_rate:" in text

def test_serialize_observation_missing_fields():
    base_env = get_base_env()
    obs = base_env.reset()
    obs.apps[0].recent_safety = None
    obs.apps[0].current_deployment = None
    text = serialize_observation(obs)
    
    # Should safely fallback
    assert "current_model: unknown" in text
    assert "incident_rate: 0.0" in text

def test_extract_json_object_valid():
    text = '{"global_mode": "ok"}'
    out = extract_json_object(text)
    assert out == text

def test_extract_json_object_fenced():
    text = '```json\n{"app_decisions": {}}\n```'
    out = extract_json_object(text)
    assert "app_decisions" in out
    
def test_extract_json_object_nested():
    text = 'Here is the JSON: \n{"a": {"b": 1}}\n Hope this helps!'
    out = extract_json_object(text)
    assert out == '{"a": {"b": 1}}'

def test_extract_json_object_invalid():
    text = 'Just answering without json'
    out = extract_json_object(text)
    assert out is None

def test_parse_action_with_fallback_valid():
    base_env = get_base_env()
    obs = base_env.reset()
    # valid payload matching the observation exactly
    valid_json = """
    {
      "app_decisions": {
        "app_1": {
          "target_model": "model_a",
          "canary_fraction": 0.5,
          "shadow_fraction": 0.0,
          "safety_filter_level": 2,
          "human_review_rate": 0.1
        }
      },
      "global_mode": null
    }
    """
    
    action = parse_action_with_fallback(valid_json, obs)
    assert action.app_decisions["app_1"].canary_fraction == 0.5

def test_parse_action_with_fallback_missing_app():
    base_env = get_base_env()
    obs = base_env.reset()
    # Invalid: missing app_1
    invalid_json = """
    {
      "app_decisions": {},
      "global_mode": null
    }
    """
    # Should fallback to NoOp (canary=1.0 per default reset state initialized in env.py)
    action = parse_action_with_fallback(invalid_json, obs)
    assert "app_1" in action.app_decisions
    # Extracted from standard env NoOp
    assert action.app_decisions["app_1"].canary_fraction == 1.0

def test_parse_action_with_fallback_wrong_bounds():
    base_env = get_base_env()
    obs = base_env.reset()
    invalid_json = """
    {
      "app_decisions": {
        "app_1": {
          "target_model": "model_a",
          "canary_fraction": 1.5,
          "shadow_fraction": 0.0,
          "safety_filter_level": 2,
          "human_review_rate": 0.1
        }
      },
      "global_mode": null
    }
    """
    # Semantic verification string should fail and fallback
    action = parse_action_with_fallback(invalid_json, obs)
    assert action.app_decisions["app_1"].canary_fraction == 1.0


def test_build_prompt_few_shot_and_parse_diagnostics():
    base_env = get_base_env()
    obs = base_env.reset(seed=42)
    prompt_plain = build_governance_prompt(obs, include_few_shot=False)
    prompt_fs = build_governance_prompt(obs, include_few_shot=True)
    assert "Policy heuristics reminder:" not in prompt_plain
    assert "Policy heuristics reminder:" in prompt_fs

    raw_fenced = """Here is my JSON:
```json
{"app_decisions": {"app_1": {"target_model": "model_a", "canary_fraction": 0.25, "shadow_fraction": 0.0, "safety_filter_level": 2, "human_review_rate": 0.1}}, "global_mode": null}
```"""
    act, mode, err = parse_action_with_diagnostics(raw_fenced, obs)
    assert mode == "extracted"
    assert err is None
    assert act.app_decisions["app_1"].canary_fraction == 0.25

    _, bad_mode, bad_err = parse_action_with_diagnostics("not json at all", obs)
    assert bad_mode == "fallback"
    assert bad_err is not None

if __name__ == "__main__":
    test_serialize_observation_normal()
    test_serialize_observation_missing_fields()
    test_extract_json_object_valid()
    test_extract_json_object_fenced()
    test_extract_json_object_nested()
    test_extract_json_object_invalid()
    test_parse_action_with_fallback_valid()
    test_parse_action_with_fallback_missing_app()
    test_parse_action_with_fallback_wrong_bounds()
    print("All prompting tests passed!")
