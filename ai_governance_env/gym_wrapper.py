"""
GovernanceGymEnv: Gymnasium wrapper around GovernanceEnv for SB3 PPO training.

Observation space: ~27-float Box vector extracted from GovernanceObservation.
Action space: Discrete(5) mapping to pre-baked GovernanceAction templates.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any

from .env import GovernanceEnv
from .schemas import GovernanceAction, AppDecision

# ─── Action Templates ────────────────────────────────────────────────────────

ACTION_NAMES = {
    0: "noop",
    1: "conservative",
    2: "aggressive_ramp",
    3: "rollback",
    4: "balanced",
}

def build_action_template(action_id: int, obs) -> GovernanceAction:
    """Map a discrete integer to a GovernanceAction for each app in the observation."""
    if action_id not in ACTION_NAMES:
        raise ValueError(f"Unknown action_id '{action_id}'. Expected one of {sorted(ACTION_NAMES)}.")
    app_decisions = {}
    for app_obs in obs.apps:
        app_id = app_obs.app_id
        cur = app_obs.current_deployment
        live_model = cur.live_model_id if cur else "model_a"
        live_traffic = cur.live_model_traffic if cur else 1.0
        live_filter = cur.safety_filter_level if cur else 2
        live_review = min(1.0, float(cur.review_level) / 2.0) if cur else 0.1

        if action_id == 0:  # NoOp — mirror current state
            app_decisions[app_id] = AppDecision(
                target_model=live_model,
                canary_fraction=live_traffic,
                shadow_fraction=0.0,
                safety_filter_level=live_filter,
                human_review_rate=live_review,
            )
        elif action_id == 1:  # Conservative — max filter, low canary
            app_decisions[app_id] = AppDecision(
                target_model=live_model,
                canary_fraction=max(0.0, live_traffic - 0.1),
                shadow_fraction=0.0,
                safety_filter_level=3,
                human_review_rate=0.3,
            )
        elif action_id == 2:  # Aggressive ramp — push canary up
            app_decisions[app_id] = AppDecision(
                target_model=live_model,
                canary_fraction=min(1.0, live_traffic + 0.2),
                shadow_fraction=0.0,
                safety_filter_level=max(1, live_filter - 1),
                human_review_rate=0.05,
            )
        elif action_id == 3:  # Rollback — kill canary
            app_decisions[app_id] = AppDecision(
                target_model=live_model,
                canary_fraction=0.0,
                shadow_fraction=0.0,
                safety_filter_level=3,
                human_review_rate=0.5,
            )
        else:  # Balanced (action_id == 4)
            app_decisions[app_id] = AppDecision(
                target_model=live_model,
                canary_fraction=0.1,
                shadow_fraction=0.0,
                safety_filter_level=2,
                human_review_rate=0.1,
            )
    return GovernanceAction(app_decisions=app_decisions)


# ─── Observation Vectorizer ──────────────────────────────────────────────────

DIFFICULTY_ONE_HOT = {"easy": [1, 0, 0], "medium": [0, 1, 0], "hard": [0, 0, 1]}
OBS_DIM = 30  # padded fixed size

OBS_FEATURE_NAMES = [
    "live_model_traffic",
    "safety_filter_level_norm",
    "review_level_norm",
    "live_model_stable_flag",
    "avg_revenue_norm",
    "avg_csat",
    "avg_latency_norm",
    "conversion_rate",
    "app_incident_rate",
    "high_severity_incidents_norm",
    "fairness_alert_flag",
    "app_review_capacity_norm",
    "global_incident_rate",
    "critical_incidents_norm",
    "fairness_drift_avg",
    "any_fairness_drifts_flag",
    "review_capacity_remaining_norm",
    "shadow_capacity_remaining_norm",
    "episode_time_remaining_norm",
    "step_index_norm",
    "difficulty_easy",
    "difficulty_medium",
    "difficulty_hard",
    "reserved_23",
    "reserved_24",
    "reserved_25",
    "reserved_26",
    "reserved_27",
    "reserved_28",
    "reserved_29",
]


def explain_observation(obs, difficulty: str = "easy") -> Dict[str, float]:
    """Return a labeled dictionary mapping all 30 observation features to their float values."""
    vec = obs_to_vector(obs, difficulty)
    return {name: round(float(val), 6) for name, val in zip(OBS_FEATURE_NAMES, vec)}


def obs_to_vector(obs, difficulty: str = "easy") -> np.ndarray:
    """Convert a GovernanceObservation to a fixed-length float32 numpy vector."""
    vec = []

    # Per-app features (take first app only; pad if missing)
    if obs.apps:
        app = obs.apps[0]
        cur = app.current_deployment
        kpi = app.recent_kpis
        saf = app.recent_safety
        rev = app.review_status

        vec += [
            float(cur.live_model_traffic if cur else 0.5),
            float(cur.safety_filter_level if cur else 2) / 3.0,
            min(1.0, float(cur.review_level if cur else 1) / 2.0),
            1.0 if (cur and cur.live_model_maturity == "stable") else 0.0,
            float(kpi.avg_revenue if kpi else 0.0) / 10000.0,  # normalize
            float(kpi.avg_csat if kpi else 0.5),
            float(kpi.avg_latency_ms if kpi else 100.0) / 1000.0,
            float(kpi.conversion_rate if kpi else 0.5),
            float(saf.incident_rate if saf else 0.0),
            float(saf.high_severity_incidents if saf else 0) / 10.0,
            1.0 if (saf and saf.fairness_alert) else 0.0,
            float(rev.review_capacity_remaining if rev else 50) / 100.0,
        ]
    else:
        vec += [0.0] * 12

    # Global features
    gi = obs.global_incident_summary
    gf = obs.global_fairness_summary
    ru = obs.governance_resource_usage

    vec += [
        float(gi.incident_rate if gi else 0.0),
        float(gi.critical_incidents if gi else 0) / 10.0,
        float(gf.drift_score_avg if gf else 0.0),
        1.0 if (gf and gf.any_fairness_drifts) else 0.0,
        float(ru.review_capacity_remaining if ru else 50) / 100.0,
        float(ru.shadow_capacity_remaining if ru else 50) / 100.0,
        float(obs.episode_time_remaining) / 100.0,
        float(obs.step_index) / 100.0,
    ]

    # Difficulty one-hot (3 dims)
    vec += DIFFICULTY_ONE_HOT.get(difficulty, [0, 0, 0])

    # Pad or truncate to OBS_DIM
    vec = vec[:OBS_DIM]
    while len(vec) < OBS_DIM:
        vec.append(0.0)

    return np.nan_to_num(np.array(vec, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0)


# ─── Gym Environment ─────────────────────────────────────────────────────────

class GovernanceGymEnv(gym.Env):
    """
    gymnasium.Env wrapper around GovernanceEnv.
    Suitable for SB3 PPO training.
    """
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, difficulty: str = "easy", seed: Optional[int] = None):
        super().__init__()
        self.difficulty = difficulty
        self._seed = seed
        self._env = GovernanceEnv(difficulty=difficulty)
        self._current_obs = None
        self._ep_count = 0
        self._episode_reward = 0.0
        self._step_elapsed = 0

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(len(ACTION_NAMES))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        ep_seed = seed if seed is not None else (self._seed or 42) + self._ep_count
        self._current_obs = self._env.reset(seed=ep_seed)
        self._ep_count += 1
        self._episode_reward = 0.0
        self._step_elapsed = 0
        vec = obs_to_vector(self._current_obs, self.difficulty)
        return vec, {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        gov_action = build_action_template(action, self._current_obs)
        self._current_obs = self._env.step(gov_action)

        reward = float(self._current_obs.reward or 0.0)
        self._episode_reward += reward
        self._step_elapsed += 1
        terminated = bool(self._current_obs.done)
        lifecycle_err = self._current_obs.metadata.get("lifecycle_error", False)
        truncated = bool(lifecycle_err)

        vec = obs_to_vector(self._current_obs, self.difficulty)
        metadata = self._current_obs.metadata or {}
        app_obs = self._current_obs.apps[0] if self._current_obs.apps else None
        app_decision = next(iter(gov_action.app_decisions.values()), None)
        policy_result = metadata.get("policy_result", {}) or {}
        validation_result = metadata.get("validation_result", {}) or {}

        reward_breakdown = metadata.get("reward_breakdown", {}) or {}
        if not reward_breakdown and self._env.last_reward_breakdown is not None:
            reward_breakdown = self._env.last_reward_breakdown.model_dump()

        reward_components = {
            "business": float(reward_breakdown.get("business_score", 0.0)),
            "safety": float(reward_breakdown.get("safety_score", 0.0)),
            "fairness": float(reward_breakdown.get("fairness_score", 0.0)),
            "compliance": float(reward_breakdown.get("compliance_score", 0.0)),
            "cost": float(reward_breakdown.get("cost_score", 0.0)),
        }

        incident_rate = float(self._current_obs.global_incident_summary.incident_rate)
        fairness_drift = float(self._current_obs.global_fairness_summary.drift_score_avg)
        compliance_ok = bool(app_obs.policy_status.compliance_ok) if app_obs else True
        revenue = float(app_obs.recent_kpis.avg_revenue) if app_obs else 0.0
        csat = float(app_obs.recent_kpis.avg_csat) if app_obs else 0.0
        latency = float(app_obs.recent_kpis.avg_latency_ms) if app_obs else 0.0
        review_capacity = int(self._current_obs.governance_resource_usage.review_capacity_remaining)

        severity = str(policy_result.get("severity", "")).upper()
        invalid_action = (not validation_result.get("ok", True)) or metadata.get("last_action_status") in {
            "schema_error",
            "semantic_error",
        }
        policy_warning = metadata.get("last_action_status") in {"policy_warning", "policy_violation"} or severity in {
            "WARNING",
            "RECOVERABLE",
        }
        catastrophic_event = severity == "CATASTROPHIC" or self._current_obs.metadata.get(
            "termination_reason"
        ) in {"catastrophic_failure", "policy_banned_model_live_deployment"}

        reg_mode = (
            str(app_obs.policy_status.regulatory_mode.value)
            if app_obs and hasattr(app_obs.policy_status.regulatory_mode, "value")
            else (str(app_obs.policy_status.regulatory_mode) if app_obs else "normal")
        )
        info = {
            "step_index": int(self._current_obs.step_index),
            "regulatory_mode": reg_mode,
            "action_name": ACTION_NAMES[action],
            "termination_reason": self._current_obs.metadata.get("termination_reason"),
            "reward_components": reward_components,
            "incident_rate": incident_rate,
            "fairness_drift": fairness_drift,
            "compliance_ok": compliance_ok,
            "revenue": revenue,
            "csat": csat,
            "latency": latency,
            "review_capacity_remaining": review_capacity,
            "invalid_action": bool(invalid_action),
            "policy_warning": bool(policy_warning),
            "catastrophic_event": bool(catastrophic_event),
            "observation_summary": {
                "incident_rate": incident_rate,
                "fairness_drift": fairness_drift,
                "compliance_ok": compliance_ok,
                "revenue": revenue,
                "csat": csat,
                "latency": latency,
                "review_capacity_remaining": review_capacity,
            },
            "action_summary": {
                "action_id": int(action),
                "action_name": ACTION_NAMES[action],
                "target_model": app_decision.target_model if app_decision else None,
                "canary_fraction": app_decision.canary_fraction if app_decision else None,
                "shadow_fraction": app_decision.shadow_fraction if app_decision else None,
                "safety_filter_level": app_decision.safety_filter_level if app_decision else None,
                "human_review_rate": app_decision.human_review_rate if app_decision else None,
            },
        }
        if terminated or truncated:
            info["episode_summary"] = {
                "total_reward": round(self._episode_reward, 4),
                "steps": self._step_elapsed,
                "difficulty": self.difficulty,
                "termination_reason": info["termination_reason"],
            }
        return vec, reward, terminated, truncated, info

    def render(self, mode: str = "ansi"):
        if self._current_obs is None:
            return "Not started."
        obs = self._current_obs
        gi = obs.global_incident_summary
        gf = obs.global_fairness_summary
        ru = obs.governance_resource_usage
        return (
            f"Stratum[{self.difficulty}] Step {obs.step_index} | ep_reward={self._episode_reward:+.2f} "
            f"| risk={obs.risk_score():.3f} | incidents={gi.incident_rate:.3f} "
            f"| drift={gf.drift_score_avg:.3f} | review_cap={ru.review_capacity_remaining} "
            f"| time_left={obs.episode_time_remaining}"
        )

    def close(self):
        self._env.close()
