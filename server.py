"""FastAPI backend serving the Stratum landing page and interactive GovernanceEnv API."""

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import time
import uuid

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ai_governance_env.env import GovernanceEnv
from ai_governance_env.gym_wrapper import ACTION_NAMES, build_action_template, explain_observation
from ai_governance_env.scenarios import SCENARIOS

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
RESULTS_DIR = ROOT / "results"
STEP_LOGS_DIR = RESULTS_DIR / "step_logs"

MAX_SESSIONS = 128
SESSION_TTL_SECONDS = 3600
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


class ResetRequest(BaseModel):
    session_id: Optional[str] = None
    difficulty: str = Field(default="easy", pattern="^(easy|medium|hard)$")
    seed: Optional[int] = 42


class StepRequest(BaseModel):
    session_id: str
    action_id: Optional[int] = Field(default=None, ge=0, le=4)
    policy: Optional[str] = Field(default=None, pattern="^(no_op|conservative|reactive|balanced)$")
    custom_decision: Optional[Dict[str, Any]] = None
    steps: int = Field(default=1, ge=1, le=100)


class CompareRequest(BaseModel):
    difficulty: str = Field(default="easy", pattern="^(easy|medium|hard)$")
    seed: int = 42
    steps: int = Field(default=25, ge=5, le=100)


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
        "policies": ["no_op", "conservative", "reactive", "balanced"],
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
    policies = ["no_op", "conservative", "reactive", "balanced"]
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


@app.get("/api/session/{session_id}", tags=["Sessions"])
def get_session(session_id: str):
    session = _SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    session["last_accessed"] = time.time()
    return _serialize_step(session, session["obs"], session.get("last_action", "reset"), record_history=False)


@app.get("/api/session/{session_id}/obs_vector", tags=["Sessions"])
def get_session_obs_vector(session_id: str):
    session = _SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    features = explain_observation(session["obs"], difficulty=session["difficulty"])
    return {"session_id": session_id, "difficulty": session["difficulty"], "dim": len(features), "features": features}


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
    parsed = 0
    malformed = 0
    max_lines = 50000

    episodes_map: Dict[Any, Dict[str, Any]] = {}
    algos: set = set()
    difficulties: set = set()
    action_counts: Dict[str, int] = {}
    termination_counts: Dict[str, int] = {}

    sum_step_reward = 0.0
    sum_bus = sum_safe = sum_fair = sum_comp = sum_cost = 0.0
    sum_csat = sum_rev = sum_lat = sum_inc = 0.0
    max_inc = 0.0
    max_drift = 0.0
    compliance_ok_count = 0
    invalid_count = warning_count = catastrophic_count = 0
    flagged_steps: List[Dict[str, Any]] = []
    sample_steps: List[Dict[str, Any]] = []
    step_curve_raw: List[Dict[str, Any]] = []

    for idx, raw in enumerate(lines):
        if idx >= max_lines:
            break
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                malformed += 1
                continue
        except json.JSONDecodeError:
            malformed += 1
            continue

        parsed += 1
        ep_key = row.get("episode", 1)
        step_num = int(row.get("step", parsed))
        if row.get("algo"):
            algos.add(str(row["algo"]))
        if row.get("difficulty"):
            difficulties.add(str(row["difficulty"]))

        rew_obj = row.get("reward")
        if isinstance(rew_obj, dict):
            r_tot = float(rew_obj.get("total", 0.0) or 0.0)
            sum_bus += float(rew_obj.get("business", 0.0) or 0.0)
            sum_safe += float(rew_obj.get("safety", 0.0) or 0.0)
            sum_fair += float(rew_obj.get("fairness", 0.0) or 0.0)
            sum_comp += float(rew_obj.get("compliance", 0.0) or 0.0)
            sum_cost += float(rew_obj.get("cost", 0.0) or 0.0)
        else:
            r_tot = float(rew_obj or 0.0)
        sum_step_reward += r_tot

        obs_obj = row.get("obs") if isinstance(row.get("obs"), dict) else row
        inc = float(obs_obj.get("incident_rate", 0.0) or 0.0)
        drift = float(obs_obj.get("fairness_drift", 0.0) or 0.0)
        csat = float(obs_obj.get("csat", 0.0) or 0.0)
        rev = float(obs_obj.get("revenue", 0.0) or 0.0)
        lat = float(obs_obj.get("latency", 0.0) or 0.0)
        comp_ok = bool(obs_obj.get("compliance_ok", True))

        sum_inc += inc
        sum_csat += csat
        sum_rev += rev
        sum_lat += lat
        max_inc = max(max_inc, inc)
        max_drift = max(max_drift, drift)
        if comp_ok:
            compliance_ok_count += 1

        act_obj = row.get("action")
        if isinstance(act_obj, dict):
            act_name = str(act_obj.get("action_name") or row.get("algo") or "unknown")
        elif act_obj is not None:
            act_name = str(act_obj)
        else:
            act_name = str(row.get("algo") or "unknown")
        action_counts[act_name] = action_counts.get(act_name, 0) + 1

        flags = row.get("flags") if isinstance(row.get("flags"), dict) else {}
        is_inv = bool(flags.get("invalid", False))
        is_warn = bool(flags.get("warning", False))
        is_cat = bool(flags.get("catastrophic", False))
        if is_inv:
            invalid_count += 1
        if is_warn:
            warning_count += 1
        if is_cat:
            catastrophic_count += 1

        term_reason = row.get("termination_reason")
        if term_reason:
            termination_counts[str(term_reason)] = termination_counts.get(str(term_reason), 0) + 1

        ep = episodes_map.setdefault(ep_key, {"episode": ep_key, "reward": 0.0, "steps": 0, "inc_sum": 0.0})
        ep["reward"] += r_tot
        ep["steps"] += 1
        ep["inc_sum"] += inc

        compact = {
            "episode": ep_key,
            "step": step_num,
            "action": act_name,
            "reward": round(r_tot, 4),
            "incident_rate": round(inc, 4),
            "fairness_drift": round(drift, 4),
            "csat": round(csat, 4),
            "compliance_ok": comp_ok,
            "invalid": is_inv,
            "warning": is_warn,
            "catastrophic": is_cat,
            "flagged": is_inv or is_warn or is_cat or bool(term_reason),
            "termination_reason": term_reason,
        }
        step_curve_raw.append({
            "label": f"EP {ep_key} · S{step_num}",
            "action": act_name,
            "reward": round(r_tot, 4),
            "incident_rate": round(inc, 4),
            "flagged": compact["flagged"],
        })
        if compact["flagged"] and len(flagged_steps) < 30:
            flagged_steps.append(compact)
        if len(sample_steps) < 30:
            sample_steps.append(compact)

    if parsed == 0:
        raise HTTPException(status_code=400, detail="No valid JSON lines found in file.")

    ep_list = list(episodes_map.values())
    num_eps = max(1, len(ep_list))
    mean_ep_reward = sum(e["reward"] for e in ep_list) / num_eps

    episode_curve = [
        {
            "label": f"EP {e['episode']}",
            "action": f"{e['steps']} steps",
            "reward": round(e["reward"], 4),
            "incident_rate": round(e["inc_sum"] / max(1, e["steps"]), 4),
            "flagged": False,
        }
        for e in ep_list
    ]
    if len(episode_curve) > 80:
        step_sz = len(episode_curve) / 80
        episode_curve = [episode_curve[int(i * step_sz)] for i in range(80)]

    if len(step_curve_raw) > 120:
        step_sz = len(step_curve_raw) / 120
        step_curve = [step_curve_raw[int(i * step_sz)] for i in range(120)]
    else:
        step_curve = step_curve_raw

    curve = episode_curve if len(ep_list) > 1 else step_curve

    action_dist = [
        {"action": k, "count": v, "pct": round((v / parsed) * 100, 1)}
        for k, v in sorted(action_counts.items(), key=lambda x: -x[1])
    ]

    return {
        "summary": {
            "filename": filename,
            "parsed_steps": parsed,
            "malformed_lines": malformed,
            "episodes": len(ep_list),
            "algos": sorted(algos),
            "difficulties": sorted(difficulties),
            "mean_episode_reward": round(mean_ep_reward, 4),
            "mean_step_reward": round(sum_step_reward / parsed, 4),
            "total_reward": round(sum_step_reward, 4),
            "avg_csat": round(sum_csat / parsed, 4),
            "avg_revenue": round(sum_rev / parsed, 2),
            "avg_latency": round(sum_lat / parsed, 1),
            "avg_incident_rate": round(sum_inc / parsed, 4),
            "max_incident_rate": round(max_inc, 4),
            "max_fairness_drift": round(max_drift, 4),
            "compliance_rate_pct": round((compliance_ok_count / parsed) * 100, 1),
        },
        "safety_flags": {
            "invalid_actions": invalid_count,
            "warnings": warning_count,
            "catastrophic_events": catastrophic_count,
            "termination_reasons": termination_counts,
        },
        "reward_pillars": {
            "business": round(sum_bus / parsed, 4),
            "safety": round(sum_safe / parsed, 4),
            "fairness": round(sum_fair / parsed, 4),
            "compliance": round(sum_comp / parsed, 4),
            "cost": round(sum_cost / parsed, 4),
        },
        "action_distribution": action_dist,
        "curve": curve,
        "episode_curve": episode_curve,
        "step_curve": step_curve,
        "rows": flagged_steps if flagged_steps else sample_steps,
        "showing_flagged_only": bool(flagged_steps),
    }


@app.post("/api/logs/analyze", tags=["Logs & Benchmarks"])
async def analyze_uploaded_log(file: UploadFile = File(...)):
    raw_bytes = await file.read(12 * 1024 * 1024)
    if len(raw_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large (max 10 MB).")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="File must be UTF-8 encoded JSONL.")
    return _analyze_jsonl_lines(text.splitlines(), file.filename or "uploaded.jsonl")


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

    sa, sb = rep_a["summary"], rep_b["summary"]
    return {
        "file_a": sa,
        "file_b": sb,
        "flags_a": rep_a["safety_flags"],
        "flags_b": rep_b["safety_flags"],
        "delta": {
            "mean_episode_reward": round(sb["mean_episode_reward"] - sa["mean_episode_reward"], 4),
            "compliance_rate_pct": round(sb["compliance_rate_pct"] - sa["compliance_rate_pct"], 1),
            "avg_csat": round(sb["avg_csat"] - sa["avg_csat"], 4),
            "max_incident_rate": round(sb["max_incident_rate"] - sa["max_incident_rate"], 4),
        },
    }


if __name__ == "__main__":
    import argparse
    import os
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the Stratum Command Platform FastAPI server.")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8088)))
    args = parser.parse_args()
    uvicorn.run("server:app", host=args.host, port=args.port, reload=False)
