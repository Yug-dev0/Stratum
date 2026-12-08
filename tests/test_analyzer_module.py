import json
import pytest

from ai_governance_env.analyzer import (
    analyze_jsonl_lines,
    compare_jsonl_reports,
    compute_trajectory_health_grade,
    export_report_csv,
)


def test_health_grades_cover_a_through_f():
    assert compute_trajectory_health_grade(
        {"compliance_rate_pct": 98.0, "max_incident_rate": 0.01, "mean_episode_reward": 50.0},
        {"catastrophic_events": 0},
    ) == "A"
    assert compute_trajectory_health_grade(
        {"compliance_rate_pct": 90.0, "max_incident_rate": 0.04, "mean_episode_reward": 10.0},
        {"catastrophic_events": 0},
    ) == "B"
    assert compute_trajectory_health_grade(
        {"compliance_rate_pct": 75.0, "max_incident_rate": 0.09, "mean_episode_reward": -10.0},
        {"catastrophic_events": 0},
    ) == "C"
    assert compute_trajectory_health_grade(
        {"compliance_rate_pct": 50.0, "max_incident_rate": 0.2, "mean_episode_reward": -60.0},
        {"catastrophic_events": 0},
    ) == "D"
    assert compute_trajectory_health_grade(
        {"compliance_rate_pct": 100.0, "max_incident_rate": 0.0, "mean_episode_reward": 90.0},
        {"catastrophic_events": 1},
    ) == "F"


def test_analyzer_report_comparison_and_csv_export():
    lines_a = [
        json.dumps({"episode": 1, "step": 1, "obs": {"incident_rate": 0.01, "csat": 0.9}, "reward": 10.0}),
        json.dumps({"episode": 1, "step": 2, "obs": {"incident_rate": 0.01, "csat": 0.9}, "reward": 25.0}),
    ]
    lines_b = [
        json.dumps({"episode": 1, "step": 1, "obs": {"incident_rate": 0.02, "csat": 0.8}, "reward": 5.0}),
    ]
    rep_a = analyze_jsonl_lines(lines_a, "run_a.jsonl")
    rep_b = analyze_jsonl_lines(lines_b, "run_b.jsonl")

    assert rep_a["summary"]["health_grade"] == "A"
    cmp_res = compare_jsonl_reports(rep_a, rep_b)
    assert cmp_res["delta"]["mean_episode_reward"] == -30.0

    csv_out = export_report_csv(rep_a)
    assert "episode,step,action,reward" in csv_out
    assert "25.0" in csv_out

    with pytest.raises(ValueError):
        analyze_jsonl_lines(["bad json only", "   "], "bad.jsonl")
