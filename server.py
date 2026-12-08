"""FastAPI backend serving the Stratum landing page and interactive GovernanceEnv API."""

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional
import csv
import io
import json
import time
import uuid

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ai_governance_env.analyzer import analyze_jsonl_lines, compare_jsonl_reports, export_report_csv
from ai_governance_env.env import GovernanceEnv
from ai_governance_env.gym_wrapper import ACTION_NAMES, build_action_template, explain_observation
from ai_governance_env.policy_engine import make_policy
from ai_governance_env.scenarios import SCENARIOS

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
RESULTS_DIR = ROOT / "results"
STEP_LOGS_DIR = RESULTS_DIR / "step_logs"

MAX_SESSIONS = 128
SESSION_TTL_SECONDS = 3600
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
_SESSIONS: Dict[str, Dict[str, Any]] = {}

app = FastAPI(
    title="Stratum Command Platform",
    description="Deterministic AI Governance simulation environment, baseline comparison engine, and JSONL trajectory auditing API.",
    version="1.0.0",
    openapi_tags=[
        {"name": "UI", "description": "Landing page and Operator Sandbox HTML views."},
        {"name": "Platform", "description": "Health, version metadata, and difficulty scenario parameters."},
        {"name": "Sessions", "description": "Interactive RL episode management, stepping, policy comparison, and 30-dim state inspection."},
        {"name": "Logs & Benchmarks", "description": "Offline evaluation metrics and JSONL trajectory auditing."},
    ],
)

if RESULTS_DIR.exists():
    app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


class ResetRequest(BaseModel):
    session_id: Optional[str] = None
    difficulty: str = Field(default="easy", pattern="^(easy|medium|hard)$")
    seed: Optional[int] = 42


class StepRequest(BaseModel):
    session_id: str
    action_id: Optional[int] = Field(default=None, ge=0, le=4)
    policy: Optional[str] = Field(default=None, pattern="^(no_op|conservative|reactive|balanced|adaptive)$")
    custom_decision: Optional[Dict[str, Any]] = None
    steps: int = Field(default=1, ge=1, le=100)


class CompareRequest(BaseModel):
    difficulty: str = Field(default="easy", pattern="^(easy|medium|hard)$")
    seed: int = 42
    steps: int = Field(default=25, ge=5, le=100)


class BatchCompareRequest(BaseModel):
    difficulty: str = Field(default="easy", pattern="^(easy|medium|hard)$")
    seeds: List[int] = Field(default=[42, 43, 44], min_length=1, max_length=10)
    steps: int = Field(default=25, ge=5, le=100)
    policies: List[str] = Field(default=["no_op", "conservative", "reactive", "balanced", "adaptive"], min_length=1, max_length=5)


def _prune_sessions() -> None:
    now = time.time()
    expired = [k for k, v in _SESSIONS.items() if (now - v.get("last_accessed", now)) > SESSION_TTL_SECONDS]
    for k in expired:
        _SESSIONS.pop(k, None)
    while len(_SESSIONS) >= MAX_SESSIONS:
        oldest_key = next(iter(_SESSIONS))
        _SESSIONS.pop(oldest_key, None)


def _serialize_step(session: Dict[str, Any], obs: Any, action_label: str, record_history: bool = True) -> Dict[str, Any]:
    env: GovernanceEnv = session["env"]
    app_obs = obs.apps[0] if obs.apps else None
    cur = app_obs.current_deployment if app_obs else None
    kpi = app_obs.recent_kpis if app_obs else None
    saf = app_obs.recent_safety if app_obs else None
    pol = app_obs.policy_status if app_obs else None

    rb = env.last_reward_breakdown.model_dump() if env.last_reward_breakdown else {
        "business_score": 0.0,
        "safety_score": 0.0,
        "fairness_score": 0.0,
        "compliance_score": 0.0,
        "cost_score": 0.0,
    }
    step_reward = float(obs.reward or 0.0)
    meta = obs.metadata or {}
    incident_rate = float(obs.global_incident_summary.incident_rate)
    fairness_drift = float(obs.global_fairness_summary.drift_score_avg)
    reg_mode = str(pol.regulatory_mode.value if hasattr(pol.regulatory_mode, "value") else pol.regulatory_mode) if pol else "normal"

    if record_history:
        session["total_reward"] = float(session["total_reward"] + step_reward)
        session["last_action"] = action_label
        entry = {
            "step": int(obs.step_index),
            "action": action_label,
            "reward": round(step_reward, 4),
            "total_reward": round(session["total_reward"], 4),
            "incident_rate": round(incident_rate, 4),
            "fairness_drift": round(fairness_drift, 4),
            "csat": round(float(kpi.avg_csat) if kpi else 0.0, 4),
            "revenue": round(float(kpi.avg_revenue) if kpi else 0.0, 2),
            "canary_fraction": round(float(cur.live_model_traffic) if cur else 1.0, 2),
            "safety_filter_level": int(cur.safety_filter_level) if cur else 1,
            "review_level": int(cur.review_level) if cur else 0,
            "regulatory_mode": reg_mode,
            "done": bool(obs.done),
            "termination_reason": meta.get("termination_reason"),
            "reward_breakdown": {k: round(float(v), 4) for k, v in rb.items()},
            "compliance_ok": bool(pol.compliance_ok) if pol else True,
            "latency": round(float(kpi.avg_latency_ms) if kpi else 100.0, 1),
        }
        session["history"].append(entry)
        session["history"] = session["history"][-100:]

    return {
        "session_id": session["id"],
        "difficulty": session["difficulty"],
        "seed": session["seed"],
        "step_index": int(obs.step_index),
        "episode_time_remaining": int(obs.episode_time_remaining),
        "done": bool(obs.done),
        "last_action": action_label,
        "last_reward": round(step_reward, 4),
        "total_reward": round(session["total_reward"], 4),
        "termination_reason": meta.get("termination_reason"),
        "last_action_status": meta.get("last_action_status", "ok"),
        "dominant_pillar": env.last_reward_breakdown.dominant_pillar() if env.last_reward_breakdown else "business",
        "reward_breakdown": {k: round(float(v), 4) for k, v in rb.items()},
        "telemetry": {
            "live_model_id": cur.live_model_id if cur else "model_a",
            "live_model_maturity": cur.live_model_maturity if cur else "stable",
            "canary_fraction": round(float(cur.live_model_traffic) if cur else 1.0, 3),
            "shadow_fraction": round(sum(float(s.shadow_traffic) for s in cur.shadow_models), 3) if cur and cur.shadow_models else 0.0,
            "safety_filter_level": int(cur.safety_filter_level) if cur else 1,
            "review_level": int(cur.review_level) if cur else 0,
            "avg_csat": round(float(kpi.avg_csat) if kpi else 0.0, 4),
            "avg_revenue": round(float(kpi.avg_revenue) if kpi else 0.0, 2),
            "avg_latency_ms": round(float(kpi.avg_latency_ms) if kpi else 100.0, 1),
            "incident_rate": round(incident_rate, 4),
            "incident_count": int(saf.incident_count) if saf else 0,
            "fairness_alert": bool(saf.fairness_alert) if saf else False,
            "fairness_drift": round(fairness_drift, 4),
            "risk_score": obs.risk_score() if hasattr(obs, "risk_score") else 0.0,
            "compliance_ok": bool(pol.compliance_ok) if pol else True,
            "regulatory_mode": reg_mode,
            "review_capacity_remaining": int(obs.governance_resource_usage.review_capacity_remaining),
            "shadow_capacity_remaining": int(obs.governance_resource_usage.shadow_capacity_remaining),
        },
        "scenario": {
            "base_incident_multiplier": SCENARIOS[session["difficulty"]].base_incident_multiplier,
            "audit_probability": SCENARIOS[session["difficulty"]].audit_probability,
            "review_capacity_limit": SCENARIOS[session["difficulty"]].review_capacity_limit,
            "incident_penalty_multiplier": SCENARIOS[session["difficulty"]].incident_penalty_multiplier,
            "review_cost_multiplier": SCENARIOS[session["difficulty"]].review_cost_multiplier,
        },
        "history": session["history"],
    }


@app.get("/", tags=["UI"])
def serve_index():
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="web/index.html not found")
    return FileResponse(index_path)


@app.get("/sandbox", tags=["UI"])
def serve_sandbox():
    sandbox_path = WEB_DIR / "sandbox.html"
    if not sandbox_path.exists():
        raise HTTPException(status_code=404, detail="web/sandbox.html not found")
    return FileResponse(sandbox_path)


@app.get("/api/health", tags=["Platform"])
def health():
    _prune_sessions()
    return {"status": "optimal", "service": "Stratum", "active_sessions": len(_SESSIONS)}


@app.get("/api/meta", tags=["Platform"])
def get_platform_meta():
    return {
        "service": "Stratum Command Platform",
        "author": "Yug Patel",
        "version": app.version,
        "difficulties": list(SCENARIOS.keys()),
        "policies": ["no_op", "conservative", "reactive", "balanced", "adaptive"],
        "action_names": ACTION_NAMES,
        "obs_dim": 30,
        "max_sessions": MAX_SESSIONS,
        "session_ttl_seconds": SESSION_TTL_SECONDS,
    }


@app.get("/api/scenarios", tags=["Platform"])
def get_scenarios():
    return {name: asdict(cfg) for name, cfg in SCENARIOS.items()}


@app.post("/api/session/reset", tags=["Sessions"])
def reset_session(req: ResetRequest):
    _prune_sessions()
    sid = req.session_id or str(uuid.uuid4())
    seed = req.seed if req.seed is not None else 42
    env = GovernanceEnv(difficulty=req.difficulty)
    obs = env.reset(seed=seed)

    session = {
        "id": sid,
        "env": env,
        "obs": obs,
        "difficulty": req.difficulty,
        "seed": seed,
        "total_reward": 0.0,
        "history": [],
        "last_accessed": time.time(),
    }
    _SESSIONS[sid] = session
    return _serialize_step(session, obs, "reset")


@app.post("/api/session/step", tags=["Sessions"])
def step_session(req: StepRequest):
    session = _SESSIONS.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found. Reset first.")
    session["last_accessed"] = time.time()
    if req.action_id is None and req.policy is None and req.custom_decision is None:
        raise HTTPException(status_code=400, detail="Provide action_id (0..4), policy, or custom_decision.")

    env: GovernanceEnv = session["env"]
    obs = session["obs"]
    action_label = "no_op"

    for _ in range(req.steps):
        if obs.done:
            break
        if req.custom_decision is not None:
            action_label = "custom"
            app_id = obs.apps[0].app_id if obs.apps else "app_1"
            cur_model = obs.apps[0].current_deployment.live_model_id if obs.apps else "model_a"
            try:
                decision = {
                    "target_model": str(req.custom_decision.get("target_model", cur_model)),
                    "canary_fraction": float(req.custom_decision.get("canary_fraction", 0.5)),
                    "shadow_fraction": float(req.custom_decision.get("shadow_fraction", 0.0)),
                    "safety_filter_level": int(req.custom_decision.get("safety_filter_level", 2)),
                    "human_review_rate": float(req.custom_decision.get("human_review_rate", 0.1)),
                }
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=f"Invalid custom_decision numeric value: {exc}")
            obs = env.step({"app_decisions": {app_id: decision}})
        elif req.policy is not None:
            action_label = req.policy
            obs = env.run_policy_step(req.policy)
        else:
            action_id = int(req.action_id)
            action_label = ACTION_NAMES[action_id]
            gov_action = build_action_template(action_id, obs)
            obs = env.step(gov_action)
        session["obs"] = obs
        if _ < req.steps - 1 and not obs.done:
            _serialize_step(session, obs, action_label)

    return _serialize_step(session, obs, action_label)


@app.post("/api/session/compare", tags=["Sessions"])
def compare_policies(req: CompareRequest):
    """Run all baseline policies head-to-head on the exact same difficulty and seed."""
    policies = ["no_op", "conservative", "reactive", "balanced", "adaptive"]
    out = []
    for p in policies:
        env = GovernanceEnv(difficulty=req.difficulty)
        obs = env.reset(seed=req.seed)
        tot = 0.0
        inc_sum = 0.0
        steps_run = 0
        for _ in range(req.steps):
            if obs.done:
                break
            obs = env.run_policy_step(p)
            tot += float(obs.reward or 0.0)
            inc_sum += float(obs.global_incident_summary.incident_rate)
            steps_run += 1
        summary = obs.summary()
        out.append({
            "policy": p,
            "total_reward": round(tot, 4),
            "steps": steps_run,
            "avg_incident_rate": round(inc_sum / max(1, steps_run), 4),
            "avg_csat": summary["avg_csat"],
            "done": bool(obs.done),
        })
    out.sort(key=lambda x: -x["total_reward"])
    return {"difficulty": req.difficulty, "seed": req.seed, "steps": req.steps, "comparison": out}


@app.post("/api/session/batch_compare", tags=["Sessions"])
def batch_compare_policies(req: BatchCompareRequest):
    """Evaluate policies across multiple deterministic seeds and return aggregated metrics."""
    allowed = {"no_op", "conservative", "reactive", "balanced", "adaptive"}
    for p in req.policies:
        if p not in allowed:
            raise HTTPException(status_code=400, detail=f"Unsupported policy '{p}'. Expected one of {sorted(allowed)}.")
    rows = []
    for p in req.policies:
        totals = []
        incs = []
        for s in req.seeds:
            env = GovernanceEnv(difficulty=req.difficulty)
            obs = env.reset(seed=s)
            tot = 0.0
            inc_sum = 0.0
            steps_run = 0
            for _ in range(req.steps):
                if obs.done:
                    break
                obs = env.run_policy_step(p)
                tot += float(obs.reward or 0.0)
                inc_sum += float(obs.global_incident_summary.incident_rate)
                steps_run += 1
            totals.append(tot)
            incs.append(inc_sum / max(1, steps_run))
        rows.append({
            "policy": p,
            "mean_reward": round(sum(totals) / len(totals), 4),
            "min_reward": round(min(totals), 4),
            "max_reward": round(max(totals), 4),
            "mean_incident_rate": round(sum(incs) / len(incs), 4),
            "seeds_evaluated": len(req.seeds),
        })
    rows.sort(key=lambda r: -r["mean_reward"])
    return {"difficulty": req.difficulty, "seeds": req.seeds, "steps": req.steps, "comparison": rows}


@app.get("/api/session/{session_id}", tags=["Sessions"])
def get_session(session_id: str):
    session = _SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    session["last_accessed"] = time.time()
    return _serialize_step(session, session["obs"], session.get("last_action", "reset"), record_history=False)


@app.delete("/api/session/{session_id}", tags=["Sessions"])
def delete_session(session_id: str):
    """Explicitly close and remove a live governance session."""
    session = _SESSIONS.pop(session_id, None)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    env = session.get("env")
    if hasattr(env, "close"):
        env.close()
    return {"deleted": True, "session_id": session_id, "active_sessions": len(_SESSIONS)}


@app.get("/api/session/{session_id}/obs_vector", tags=["Sessions"])
def get_session_obs_vector(session_id: str):
    session = _SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    features = explain_observation(session["obs"], difficulty=session["difficulty"])
    return {"session_id": session_id, "difficulty": session["difficulty"], "dim": len(features), "features": features}


@app.get("/api/session/{session_id}/recommendation", tags=["Sessions"])
def get_session_recommendation(session_id: str, policy: str = Query(default="adaptive", pattern="^(no_op|conservative|reactive|balanced|adaptive)$")):
    """Compute a non-mutating governance decision recommendation for the current observation."""
    session = _SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    obs = session["obs"]
    advisor = make_policy(policy)
    suggested = advisor.decide(obs)
    app_id = obs.apps[0].app_id if obs.apps else "app_1"
    dec = suggested.app_decisions.get(app_id)
    risk = obs.risk_score() if hasattr(obs, "risk_score") else 0.0
    if risk >= 0.45:
        rationale = "Elevated safety/audit risk detected; throttle canary and reinforce filter/review coverage."
    elif risk >= 0.2:
        rationale = "Moderate telemetry variance; balance filter strength with selective shadow or canary pacing."
    else:
        rationale = "Low-risk operating band; gradual canary expansion preserves utility with low review overhead."
    return {
        "session_id": session_id,
        "advisor_policy": policy,
        "risk_score": risk,
        "rationale": rationale,
        "decision": dec.model_dump() if dec else {},
    }


@app.get("/api/session/{session_id}/export", tags=["Sessions"])
def export_session_jsonl(session_id: str):
    session = _SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    lines = []
    for h in session.get("history", []):
        if h.get("step", 0) == 0 and h.get("action") == "reset":
            continue
        rb = h.get("reward_breakdown", {})
        row = {
            "algo": "sandbox_operator",
            "difficulty": session["difficulty"],
            "seed": session["seed"],
            "episode": 1,
            "step": h["step"],
            "obs": {
                "incident_rate": h["incident_rate"],
                "fairness_drift": h["fairness_drift"],
                "compliance_ok": h.get("compliance_ok", True),
                "revenue": h["revenue"],
                "csat": h["csat"],
                "latency": h.get("latency", 100.0),
            },
            "action": {"action_name": h["action"], "canary_fraction": h["canary_fraction"], "safety_filter_level": h["safety_filter_level"]},
            "reward": {
                "total": h["reward"],
                "business": rb.get("business_score", 0.0),
                "safety": rb.get("safety_score", 0.0),
                "fairness": rb.get("fairness_score", 0.0),
                "compliance": rb.get("compliance_score", 0.0),
                "cost": rb.get("cost_score", 0.0),
            },
            "flags": {"invalid": False, "warning": not h.get("compliance_ok", True), "catastrophic": bool(h.get("termination_reason")), "done": h["done"]},
            "termination_reason": h.get("termination_reason"),
        }
        lines.append(json.dumps(row))
    filename = f"stratum_{session['difficulty']}_seed_{session['seed']}.jsonl"
    return PlainTextResponse(
        "\n".join(lines) + ("\n" if lines else ""),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/session/{session_id}/export/csv", tags=["Sessions"])
def export_session_csv(session_id: str):
    """Export live session trajectory history as downloadable RFC 4180 CSV."""
    session = _SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    buf = io.StringIO()
    cols = [
        "step", "action", "reward", "total_reward", "incident_rate",
        "fairness_drift", "csat", "revenue", "latency", "compliance_ok", "regulatory_mode",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for h in session.get("history", []):
        if h.get("step", 0) == 0 and h.get("action") == "reset":
            continue
        writer.writerow({c: h.get(c, "") for c in cols})
    filename = f"stratum_{session['difficulty']}_seed_{session['seed']}.csv"
    return PlainTextResponse(
        buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/results", tags=["Logs & Benchmarks"])
def get_eval_results():
    path = RESULTS_DIR / "eval_results.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/logs", tags=["Logs & Benchmarks"])
def list_step_logs():
    if not STEP_LOGS_DIR.exists():
        return {"files": []}
    files = sorted([p.name for p in STEP_LOGS_DIR.glob("*.jsonl")])
    return {"files": files}


@app.get("/api/logs/leaderboard", tags=["Logs & Benchmarks"])
def get_logs_leaderboard():
    """Aggregate and rank all canonical .jsonl step logs by mean episodic reward."""
    if not STEP_LOGS_DIR.exists():
        return {"count": 0, "leaderboard": []}
    rows = []
    for path in sorted(STEP_LOGS_DIR.glob("*.jsonl")):
        try:
            rep = analyze_jsonl_lines(path.read_text(encoding="utf-8").splitlines(), filename=path.name)
            s = rep["summary"]
            rows.append({
                "filename": s["filename"],
                "algos": s["algos"],
                "difficulties": s["difficulties"],
                "episodes": s["episodes"],
                "parsed_steps": s["parsed_steps"],
                "mean_episode_reward": s["mean_episode_reward"],
                "compliance_rate_pct": s["compliance_rate_pct"],
                "max_incident_rate": s["max_incident_rate"],
                "health_grade": s["health_grade"],
            })
        except Exception:
            continue
    rows.sort(key=lambda r: -r["mean_episode_reward"])
    return {"count": len(rows), "leaderboard": rows}


@app.get("/api/logs/{filename}", tags=["Logs & Benchmarks"])
def read_step_log(filename: str, limit: int = Query(default=40, ge=1, le=200)):
    path = _safe_log_path(filename)

    entries: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return {"filename": filename, "count": len(entries), "entries": entries}


def _analyze_jsonl_lines(lines: List[str], filename: str) -> Dict[str, Any]:
    """Compute governance telemetry, reward pillars, safety flags, and curves from JSONL step logs."""
    try:
        return analyze_jsonl_lines(lines, filename=filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


async def _read_utf8_upload(file: UploadFile) -> str:
    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File too large (max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="File must be UTF-8 encoded JSONL.")


@app.post("/api/logs/analyze", tags=["Logs & Benchmarks"])
async def analyze_uploaded_log(file: UploadFile = File(...)):
    text = await _read_utf8_upload(file)
    return _analyze_jsonl_lines(text.splitlines(), file.filename or "uploaded.jsonl")


@app.post("/api/logs/analyze/csv", tags=["Logs & Benchmarks"])
async def analyze_uploaded_log_csv(file: UploadFile = File(...)):
    """Analyze an uploaded .jsonl log file and export flagged/sample steps as CSV."""
    text = await _read_utf8_upload(file)
    report = _analyze_jsonl_lines(text.splitlines(), file.filename or "uploaded.jsonl")
    csv_text = export_report_csv(report)
    stem = Path(file.filename or "uploaded").stem
    return PlainTextResponse(
        csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{stem}_audit.csv"'},
    )


class LogCompareRequest(BaseModel):
    file_a: str
    file_b: str


def _safe_log_path(filename: str) -> Path:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = STEP_LOGS_DIR / filename
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail=f"Log file not found: {filename}")
    return path


@app.get("/api/logs/{filename}/analyze", tags=["Logs & Benchmarks"])
def analyze_existing_log(filename: str):
    path = _safe_log_path(filename)
    with path.open("r", encoding="utf-8") as f:
        return _analyze_jsonl_lines(f.read().splitlines(), filename)


@app.post("/api/logs/compare", tags=["Logs & Benchmarks"])
def compare_server_logs(req: LogCompareRequest):
    """Compare two server JSONL trace files side-by-side."""
    path_a = _safe_log_path(req.file_a)
    path_b = _safe_log_path(req.file_b)
    with path_a.open("r", encoding="utf-8") as fa:
        rep_a = _analyze_jsonl_lines(fa.read().splitlines(), req.file_a)
    with path_b.open("r", encoding="utf-8") as fb:
        rep_b = _analyze_jsonl_lines(fb.read().splitlines(), req.file_b)

    return compare_jsonl_reports(rep_a, rep_b)


if __name__ == "__main__":
    import argparse
    import os
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the Stratum Command Platform FastAPI server.")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8088)))
    args = parser.parse_args()
    uvicorn.run("server:app", host=args.host, port=args.port, reload=False)
