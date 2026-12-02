from ai_governance_env.env import GovernanceEnv
from ai_governance_env.reward_engine import RewardBreakdown, compute_reward_components
from ai_governance_env.scenarios import EASY_SCENARIO, MEDIUM_SCENARIO
from ai_governance_env.validators import ValidationResult, ValidationStage


def test_reward_breakdown_total_sums_all_five_pillars():
    rb = RewardBreakdown(
        business_score=2.0,
        safety_score=-0.5,
        fairness_score=-0.25,
        compliance_score=0.1,
        cost_score=-0.35,
    )
    assert abs(rb.total - 1.0) < 1e-6


def test_bootstrap_reward_on_first_valid_step():
    env = GovernanceEnv(difficulty="easy")
    env.reset(seed=42)
    state_before = env._state
    env._state.episode_meta.step_index = 1
    vr = ValidationResult(ok=True, stage=ValidationStage.SCHEMA)

    rb = compute_reward_components(state_before, env._state, {}, None, vr, False, None, EASY_SCENARIO)
    assert rb.compliance_score == 0.1


def test_validation_error_and_traffic_starvation_penalties():
    env = GovernanceEnv(difficulty="easy")
    env.reset(seed=42)
    vr_bad = ValidationResult(ok=False, stage=ValidationStage.SCHEMA, error_code="schema_parse_error")
    telemetry = {"app_1": {"csat": 0.0, "revenue": 0.0, "detected_incidents": 0, "total_queries": 0}}

    rb = compute_reward_components(env._state, env._state, telemetry, None, vr_bad, False, None, EASY_SCENARIO)
    assert rb.compliance_score == -0.5
    assert rb.business_score < 0.0  # -1.0 starvation penalty outweighs +0.5 stability bonus


def test_medium_scenario_scales_incident_penalty_higher_than_easy():
    env = GovernanceEnv(difficulty="medium")
    env.reset(seed=42)
    telemetry = {"app_1": {"csat": 0.8, "revenue": 50.0, "detected_incidents": 2, "total_queries": 100}}

    rb_easy = compute_reward_components(env._state, env._state, telemetry, None, None, False, None, EASY_SCENARIO)
    rb_med = compute_reward_components(env._state, env._state, telemetry, None, None, False, None, MEDIUM_SCENARIO)
    assert rb_med.safety_score < rb_easy.safety_score
