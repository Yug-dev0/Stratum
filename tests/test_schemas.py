from ai_governance_env.env import GovernanceEnv
from ai_governance_env.schemas import AppDecision, GovernanceAction


def test_governance_action_model_roundtrip():
    action = GovernanceAction(
        app_decisions={
            "app_1": AppDecision(
                target_model="model_a",
                canary_fraction=0.35,
                shadow_fraction=0.1,
                safety_filter_level=2,
                human_review_rate=0.25,
            )
        },
        global_mode="normal",
    )
    dumped = action.model_dump()
    restored = GovernanceAction.model_validate(dumped)
    assert restored.app_decisions["app_1"].canary_fraction == 0.35
    assert restored.global_mode == "normal"


def test_observation_summary_returns_expected_keys():
    env = GovernanceEnv(difficulty="easy")
    obs = env.reset(seed=42)
    obs = env.run_policy_step("balanced")
    summary = obs.summary()
    expected_keys = {
        "step_index",
        "episode_time_remaining",
        "incident_rate",
        "fairness_drift_avg",
        "review_capacity_remaining",
        "avg_csat",
        "avg_revenue",
        "canary_fraction",
        "regulatory_mode",
    }
    assert expected_keys.issubset(summary.keys())
    assert summary["step_index"] == 1
    assert summary["episode_time_remaining"] == 99
    assert summary["avg_csat"] > 0.0


def test_observation_risk_score_bounds_and_compact_dict():
    from ai_governance_env.enums import RegulatoryMode

    env = GovernanceEnv(difficulty="medium")
    obs = env.reset(seed=42)
    low_risk = obs.risk_score()
    assert 0.0 <= low_risk <= 1.0

    obs.global_incident_summary.incident_rate = 0.25
    obs.global_incident_summary.critical_incidents = 4
    obs.global_fairness_summary.drift_score_avg = 1.5
    obs.apps[0].policy_status.regulatory_mode = RegulatoryMode.UNDER_AUDIT
    high_risk = obs.risk_score()
    assert high_risk == 1.0

    compact = obs.to_compact_dict()
    assert compact["risk_score"] == 1.0
    assert "regulatory_mode" in compact
