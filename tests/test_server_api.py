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
    bad_num = client.post(
        "/api/session/step",
        json={"session_id": sid, "custom_decision": {"canary_fraction": "not-a-float"}},
    )
    assert bad_num.status_code == 400


def test_meta_and_scenarios_endpoints():
    meta_res = client.get("/api/meta")
    assert meta_res.status_code == 200
    meta = meta_res.json()
    assert meta["obs_dim"] == 30
    assert "balanced" in meta["policies"]

    scen_res = client.get("/api/scenarios")
    assert scen_res.status_code == 200
    scen = scen_res.json()
    assert {"easy", "medium", "hard"}.issubset(scen.keys())
    assert scen["hard"]["base_incident_multiplier"] > scen["easy"]["base_incident_multiplier"]


def test_session_get_export_obs_vector_and_compare():
    sid = client.post("/api/session/reset", json={"difficulty": "easy", "seed": 42}).json()["session_id"]
    client.post("/api/session/step", json={"session_id": sid, "policy": "balanced", "steps": 3})

    get_res = client.get(f"/api/session/{sid}")
    assert get_res.status_code == 200
    assert get_res.json()["step_index"] == 3

    vec_res = client.get(f"/api/session/{sid}/obs_vector")
    assert vec_res.status_code == 200
    vec = vec_res.json()
    assert vec["dim"] == 30
    assert len(vec["features"]) == 30

    exp_res = client.get(f"/api/session/{sid}/export")
    assert exp_res.status_code == 200
    assert len(exp_res.text.strip().splitlines()) == 3

    cmp_res = client.post("/api/session/compare", json={"difficulty": "easy", "seed": 42, "steps": 10})
    assert cmp_res.status_code == 200
    cmp_list = cmp_res.json()["comparison"]
    assert {item["policy"] for item in cmp_list} == {"no_op", "conservative", "reactive", "balanced", "adaptive"}


def test_logs_compare_endpoint():
    files = client.get("/api/logs").json()["files"]
    if len(files) >= 2:
        res = client.post("/api/logs/compare", json={"file_a": files[0], "file_b": files[1]})
        assert res.status_code == 200
        body = res.json()
        assert {"file_a", "file_b", "delta"}.issubset(body.keys())
    bad = client.post("/api/logs/compare", json={"file_a": "missing_a.jsonl", "file_b": files[0]})
    assert bad.status_code == 404


def test_session_recommendation_csv_export_delete_and_batch_compare():
    reset_res = client.post("/api/session/reset", json={"difficulty": "easy", "seed": 42})
    assert "X-Process-Time-Ms" in reset_res.headers
    body = reset_res.json()
    sid = body["session_id"]
    assert "risk_score" in body["telemetry"]
    assert "dominant_pillar" in body

    client.post("/api/session/step", json={"session_id": sid, "policy": "adaptive", "steps": 3})

    rec_res = client.get(f"/api/session/{sid}/recommendation?policy=adaptive")
    assert rec_res.status_code == 200
    rec = rec_res.json()
    assert rec["advisor_policy"] == "adaptive"
    assert 0.0 <= rec["risk_score"] <= 1.0
    assert "safety_filter_level" in rec["decision"]

    csv_res = client.get(f"/api/session/{sid}/export/csv")
    assert csv_res.status_code == 200
    assert "step,action,reward,total_reward" in csv_res.text
    assert len(csv_res.text.strip().splitlines()) == 4  # header + 3 steps

    batch_res = client.post(
        "/api/session/batch_compare",
        json={"difficulty": "easy", "seeds": [42, 43], "steps": 5, "policies": ["balanced", "adaptive"]},
    )
    assert batch_res.status_code == 200
    cmp_rows = batch_res.json()["comparison"]
    assert {r["policy"] for r in cmp_rows} == {"balanced", "adaptive"}

    del_res = client.delete(f"/api/session/{sid}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True
    assert client.get(f"/api/session/{sid}").status_code == 404


def test_logs_leaderboard_csv_audit_and_size_guard():
    lb_res = client.get("/api/logs/leaderboard")
    assert lb_res.status_code == 200
    lb = lb_res.json()
    assert lb["count"] >= 1
    assert "health_grade" in lb["leaderboard"][0]

    payload = b'{"step": 1, "reward": 2.0, "obs": {"incident_rate": 0.01}}\n'
    csv_res = client.post("/api/logs/analyze/csv", files={"file": ("trace.jsonl", payload, "application/jsonl")})
    assert csv_res.status_code == 200
    assert "episode,step,action,reward" in csv_res.text

    oversized = b"x" * (5 * 1024 * 1024 + 64)
    too_big = client.post("/api/logs/analyze", files={"file": ("big.jsonl", oversized, "application/jsonl")})
    assert too_big.status_code == 413

