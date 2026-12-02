from fastapi.testclient import TestClient

from server import app

client = TestClient(app)


def test_landing_and_sandbox_pages_render():
    res_home = client.get("/")
    assert res_home.status_code == 200
    assert "Stratum" in res_home.text

    res_sb = client.get("/sandbox")
    assert res_sb.status_code == 200
    assert "OPERATOR SANDBOX" in res_sb.text.upper()


def test_health_results_and_logs_listing():
    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    assert res_health.json()["service"] == "Stratum"

    res_eval = client.get("/api/results")
    assert res_eval.status_code == 200
    assert {"easy", "medium", "hard"}.issubset(res_eval.json().keys())

    res_logs = client.get("/api/logs")
    assert res_logs.status_code == 200
    files = res_logs.json()["files"]
    assert len(files) >= 1

    res_read = client.get(f"/api/logs/{files[0]}?limit=5")
    assert res_read.status_code == 200
    assert res_read.json()["count"] <= 5


def test_step_log_endpoint_blocks_missing_and_traversal():
    assert client.get("/api/logs/nonexistent_file_xyz.jsonl").status_code == 404
    assert client.get("/api/logs/..%5Csecret.jsonl").status_code in (400, 404)


def test_session_reset_and_step_modes():
    reset_res = client.post("/api/session/reset", json={"difficulty": "easy", "seed": 42})
    assert reset_res.status_code == 200
    data = reset_res.json()
    sid = data["session_id"]
    assert data["step_index"] == 0
    assert data["difficulty"] == "easy"

    step_discrete = client.post("/api/session/step", json={"session_id": sid, "action_id": 4, "steps": 2})
    assert step_discrete.status_code == 200
    assert step_discrete.json()["step_index"] == 2

    step_policy = client.post("/api/session/step", json={"session_id": sid, "policy": "conservative", "steps": 3})
    assert step_policy.status_code == 200
    assert step_policy.json()["step_index"] == 5

    step_custom = client.post(
        "/api/session/step",
        json={
            "session_id": sid,
            "custom_decision": {"canary_fraction": 0.4, "safety_filter_level": 3, "human_review_rate": 0.25},
            "steps": 1,
        },
    )
    assert step_custom.status_code == 200
    assert step_custom.json()["step_index"] == 6
    assert step_custom.json()["telemetry"]["canary_fraction"] == 0.4


def test_session_step_error_handling():
    assert client.post("/api/session/step", json={"session_id": "missing-id", "action_id": 0}).status_code == 404

    sid = client.post("/api/session/reset", json={"difficulty": "easy", "seed": 1}).json()["session_id"]
    assert client.post("/api/session/step", json={"session_id": sid}).status_code == 400

