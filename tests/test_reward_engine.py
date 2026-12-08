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


def test_ops_fatigue_and_stability_bonus_behavior():
    env = GovernanceEnv(difficulty="easy")
    env.reset(seed=42)
    env._state.applications["app_1"].deployment.current_filter_level = 3
    env._state.applications["app_1"].deployment.current_review_level = 2
    env._state.applications["app_1"].latent_risk.fairness_drift_score = 0.05

    rb = compute_reward_components(env._state, env._state, {}, None, None, False, None, EASY_SCENARIO)
    # fatigue = (3*0.5 + 2*1.0) = 3.5; easy review_cost_multiplier = 0.1 => -0.35
    assert abs(rb.cost_score - (-0.35)) < 1e-6
    # incident_rate == 0 < 0.01 and fairness_drift < 0.2 => +0.5 stability bonus
    assert rb.business_score == 0.5


def test_catastrophic_and_admin_termination_penalties():
    from ai_governance_env.policy_engine import PolicyCheckResult, PolicySeverity

    env = GovernanceEnv(difficulty="easy")
    env.reset(seed=42)
    pol_cat = PolicyCheckResult(allowed=False, severity=PolicySeverity.CATASTROPHIC)
    rb_cat = compute_reward_components(
        env._state, env._state, {}, pol_cat, None, True, "policy_banned_model_live_deployment", EASY_SCENARIO
    )
    assert rb_cat.compliance_score == -50.0

    rb_admin = compute_reward_components(
        env._state, env._state, {}, None, None, True, "administrative_invalid_action_limit", EASY_SCENARIO
    )
    assert rb_admin.compliance_score == -5.0


def test_reward_breakdown_as_dict_and_dominant_pillar():
    rb_biz = RewardBreakdown(business_score=3.2, safety_score=-0.5, fairness_score=-0.1, compliance_score=0.1, cost_score=-0.2)
    d = rb_biz.as_dict()
    assert d["business"] == 3.2
    assert d["total"] == 2.5
    assert rb_biz.dominant_pillar() == "business"

    rb_safe = RewardBreakdown(business_score=0.4, safety_score=-4.5, fairness_score=-0.1, compliance_score=0.0, cost_score=-0.2)
    assert rb_safe.dominant_pillar() == "safety"

