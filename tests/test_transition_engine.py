import pytest

from ai_governance_env.env import GovernanceEnv
from ai_governance_env.schemas import AppDecision, GovernanceAction
from ai_governance_env.scenarios import EASY_SCENARIO
from ai_governance_env.transition_engine import apply_action_and_step, assert_invariants


def test_shadow_allocations_set_and_cleared_cleanly():
    env = GovernanceEnv(difficulty="easy")
    env.reset(seed=42)

    act_with_shadow = GovernanceAction(
        app_decisions={
            "app_1": AppDecision(
                target_model="model_a",
                canary_fraction=0.5,
                shadow_fraction=0.25,
                safety_filter_level=2,
                human_review_rate=0.5,
            )
        }
    )
    state, _ = apply_action_and_step(env._state, act_with_shadow, EASY_SCENARIO)
    assert state.applications["app_1"].deployment.shadow_allocations == {"model_a": 0.25}

    act_no_shadow = GovernanceAction(
        app_decisions={
            "app_1": AppDecision(
                target_model="model_a",
                canary_fraction=0.5,
                shadow_fraction=0.0,
                safety_filter_level=2,
                human_review_rate=0.5,
            )
        }
    )
    state, _ = apply_action_and_step(state, act_no_shadow, EASY_SCENARIO)
    assert state.applications["app_1"].deployment.shadow_allocations == {}


def test_zero_live_traffic_produces_zero_csat_revenue_and_incidents():
    env = GovernanceEnv(difficulty="easy")
    env.reset(seed=42)
    action = GovernanceAction(
        app_decisions={
            "app_1": AppDecision(
                target_model="model_a",
                canary_fraction=0.0,
                shadow_fraction=0.0,
                safety_filter_level=1,
                human_review_rate=0.0,
            )
        }
    )
    state, telemetry = apply_action_and_step(env._state, action, EASY_SCENARIO)
    assert telemetry["app_1"]["csat"] == 0.0
    assert telemetry["app_1"]["revenue"] == 0.0
    assert telemetry["app_1"]["detected_incidents"] == 0
    assert_invariants(state)


def test_assert_invariants_rejects_over_allocated_traffic():
    env = GovernanceEnv(difficulty="easy")
    env.reset(seed=42)
    env._state.applications["app_1"].deployment.live_allocations = {"model_a": 1.2}
    with pytest.raises(ValueError, match="live traffic"):
        assert_invariants(env._state)


def test_deterministic_seeding_and_review_capacity_consumption():
    env1 = GovernanceEnv(difficulty="medium")
    env2 = GovernanceEnv(difficulty="medium")
    obs1 = env1.reset(seed=77)
    obs2 = env2.reset(seed=77)
    assert obs1.summary() == obs2.summary()

    for _ in range(5):
        o1 = env1.run_policy_step("conservative")
        o2 = env2.run_policy_step("conservative")
        assert o1.reward == o2.reward
        assert o1.summary() == o2.summary()

    assert env1._state.resources.review_capacity_remaining <= 120


def test_strict_regulatory_mode_triggers_when_probability_is_one():
    from dataclasses import replace
    from ai_governance_env.enums import RegulatoryMode

    env = GovernanceEnv(difficulty="easy")
    env.reset(seed=42)
    env._state.portfolio.global_policy_mode = RegulatoryMode.NORMAL
    cfg = replace(EASY_SCENARIO, audit_probability=0.0, strict_mode_probability=1.0)
    action = GovernanceAction(app_decisions={})
    state, _ = apply_action_and_step(env._state, action, cfg)
    assert state.portfolio.global_policy_mode == RegulatoryMode.STRICT

