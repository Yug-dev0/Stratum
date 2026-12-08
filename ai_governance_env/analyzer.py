"""Reusable JSONL trajectory analyzer, health grading, comparison, and CSV export."""

import csv
import io
import json
from typing import Any, Dict, Iterable, List


def compute_trajectory_health_grade(summary: Dict[str, Any], safety_flags: Dict[str, Any]) -> str:
    """Compute an operational A-F letter grade from compliance, incidents, and catastrophic count."""
    if safety_flags.get("catastrophic_events", 0) > 0:
        return "F"
    comp = float(summary.get("compliance_rate_pct", 100.0))
    max_inc = float(summary.get("max_incident_rate", 0.0))
    mean_ep = float(summary.get("mean_episode_reward", 0.0))
    if comp >= 95.0 and max_inc <= 0.03 and mean_ep >= 30.0:
        return "A"
    if comp >= 85.0 and max_inc <= 0.06 and mean_ep >= 0.0:
        return "B"
    if comp >= 70.0 and mean_ep >= -30.0:
        return "C"
    return "D"


def analyze_jsonl_lines(lines: Iterable[str], filename: str = "trace.jsonl", max_lines: int = 50000) -> Dict[str, Any]:
    """Compute governance telemetry, reward pillars, safety flags, health grade, and curves from JSONL lines."""
    parsed = 0
    malformed = 0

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
        raise ValueError("No valid JSON lines found in file.")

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

    summary = {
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
    }
    safety_flags = {
        "invalid_actions": invalid_count,
        "warnings": warning_count,
        "catastrophic_events": catastrophic_count,
        "termination_reasons": termination_counts,
    }
    summary["health_grade"] = compute_trajectory_health_grade(summary, safety_flags)

    return {
        "summary": summary,
        "safety_flags": safety_flags,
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


def compare_jsonl_reports(rep_a: Dict[str, Any], rep_b: Dict[str, Any]) -> Dict[str, Any]:
    """Compare two analyzed JSONL reports side-by-side and return deltas."""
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


def export_report_csv(report: Dict[str, Any]) -> str:
    """Serialize analyzed report rows into RFC 4180 CSV text."""
    buf = io.StringIO()
    columns = [
        "episode",
        "step",
        "action",
        "reward",
        "incident_rate",
        "fairness_drift",
        "csat",
        "compliance_ok",
        "invalid",
        "warning",
        "catastrophic",
        "termination_reason",
    ]
    writer = csv.DictWriter(buf, fieldnames=columns)
    writer.writeheader()
    for row in report.get("rows", []):
        writer.writerow({col: row.get(col, "") for col in columns})
    return buf.getvalue()
