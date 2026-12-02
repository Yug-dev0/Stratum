import json
from fastapi.testclient import TestClient

from server import _analyze_jsonl_lines, app

client = TestClient(app)


def test_analyze_jsonl_lines_handles_mixed_and_malformed_lines():
    lines = [
        json.dumps(
            {
                "episode": 1,
                "step": 1,
                "algo": "ppo",
                "difficulty": "easy",
                "obs": {"incident_rate": 0.01, "fairness_drift": 0.05, "compliance_ok": True, "csat": 0.88, "revenue": 100.0},
                "action": {"action_name": "balanced"},
                "reward": {"total": 1.5, "business": 1.6, "safety": 0.0, "fairness": -0.02, "compliance": 0.0, "cost": -0.08},
                "flags": {"invalid": False, "warning": False, "catastrophic": False},
            }
        ),
        "not valid json {{{",
        json.dumps(
            {
                "episode": 2,
                "step": 2,
                "algo": "greedy",
                "difficulty": "hard",
                "obs": {"incident_rate": 0.12, "fairness_drift": 0.4, "compliance_ok": False, "csat": 0.5, "revenue": 40.0},
                "action": {"action_name": "aggressive_ramp"},
                "reward": {"total": -10.0, "business": 0.5, "safety": -8.0, "fairness": -0.2, "compliance": -1.5, "cost": -0.8},
                "flags": {"invalid": False, "warning": True, "catastrophic": True},
                "termination_reason": "catastrophic_failure",
            }
        ),
    ]
    report = _analyze_jsonl_lines(lines, "test.jsonl")
    assert report["summary"]["parsed_steps"] == 2
    assert report["summary"]["malformed_lines"] == 1
    assert report["summary"]["episodes"] == 2
    assert report["summary"]["compliance_rate_pct"] == 50.0
    assert report["safety_flags"]["warnings"] == 1
    assert report["safety_flags"]["catastrophic_events"] == 1
    assert len(report["step_curve"]) == 2
    assert len(report["episode_curve"]) == 2
    assert report["showing_flagged_only"] is True


def test_upload_analyze_endpoint_accepts_generic_jsonl_and_rejects_empty():
    payload = "\n".join([
        json.dumps({"step": 1, "reward": 2.0, "incident_rate": 0.0, "action": "balanced"}),
        json.dumps({"step": 2, "reward": 1.5, "incident_rate": 0.02, "action": "conservative"}),
    ]).encode("utf-8")

    res = client.post("/api/logs/analyze", files={"file": ("generic.jsonl", payload, "application/jsonl")})
    assert res.status_code == 200
    body = res.json()
    assert body["summary"]["parsed_steps"] == 2
    assert body["summary"]["total_reward"] == 3.5

    empty_res = client.post("/api/logs/analyze", files={"file": ("empty.jsonl", b"\n\n", "application/jsonl")})
    assert empty_res.status_code == 400


def test_analyze_builtin_server_log_endpoint():
    files = client.get("/api/logs").json()["files"]
    res = client.get(f"/api/logs/{files[0]}/analyze")
    assert res.status_code == 200
    assert res.json()["summary"]["parsed_steps"] > 0
