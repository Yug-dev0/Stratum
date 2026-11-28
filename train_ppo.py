"""
Stage 1: Train SB3 PPO teacher policy/policies on GovernanceEnv.

Per difficulty:
  - Saves checkpoints to outputs_ppo/<difficulty>/
  - Saves training stats to results/ppo_training_stats_<difficulty>.json
  - Saves reward curve to results/ppo_reward_curve_<difficulty>.png
"""
import os
import json
import argparse
from datetime import datetime
import traceback

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback

from logging_utils import (
    create_run_dir,
    reset_run_files,
    reset_canonical_step_log,
    write_config,
    init_run_info,
    finalize_run_info,
    PpoTrainMetricsLogger,
    PpoEpisodeSummaryLogger,
    PpoStepLogger,
)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs_ppo")


# ─── Reward Logging Callback ─────────────────────────────────────────────────

class RewardLoggerCallback(BaseCallback):
    """Captures mean episodic reward at each rollout collection."""
    def __init__(self):
        super().__init__()
        self.reward_curve = []  # list of (timestep, mean_ep_reward)
        self._ep_rewards = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                ep_r = info["episode"]["r"]
                self._ep_rewards.append(ep_r)
                self.reward_curve.append((self.num_timesteps, float(ep_r)))
        return True


class DetailedPpoLoggingCallback(BaseCallback):
    """Logs PPO update metrics, episode summaries, and selected step traces."""

    def __init__(
        self,
        *,
        run_id: str,
        difficulty: str,
        seed: int,
        train_metrics_logger: PpoTrainMetricsLogger,
        episode_summary_logger: PpoEpisodeSummaryLogger,
        step_logger: PpoStepLogger,
        first_n_episodes: int = 3,
        every_n_episodes: int = 10,
    ):
        super().__init__()
        self.run_id = run_id
        self.difficulty = difficulty
        self.seed = seed
        self.train_metrics_logger = train_metrics_logger
        self.episode_summary_logger = episode_summary_logger
        self.step_logger = step_logger
        self.first_n_episodes = first_n_episodes
        self.every_n_episodes = every_n_episodes

        self.rollout_update_idx = 0
        self.episode_idx = 0
        self.episode_rewards: list[float] = []
        self.best_ep_reward = -float("inf")
        self.worst_ep_reward = float("inf")
        self.train_start_ts = datetime.now()
        self._reset_episode_trackers()

    def _reset_episode_trackers(self) -> None:
        self.current_step_count = 0
        self.current_total_reward = 0.0
        self.business_reward = 0.0
        self.safety_penalty = 0.0
        self.fairness_penalty = 0.0
        self.compliance_penalty = 0.0
        self.cost_penalty = 0.0
        self.incident_rates: list[float] = []
        self.fairness_drifts: list[float] = []
        self.invalid_actions = 0
        self.policy_warnings = 0
        self.catastrophic_events = 0
        self.canary_sum = 0.0
        self.safety_filter_sum = 0.0
        self.human_review_sum = 0.0
        self.last_termination_reason = "unknown"
        self._episode_step_buffer: list[dict] = []

    def _on_training_start(self) -> None:
        self.train_start_ts = datetime.now()

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        actions = self.locals.get("actions", [])
        rewards = self.locals.get("rewards", [])
        dones = self.locals.get("dones", [])

        if not infos:
            return True

        # n_envs=1 in this project; keep logic straightforward and stable.
        info = infos[0] or {}
        action_val = int(actions[0]) if len(actions) > 0 else None
        reward_val = float(rewards[0]) if len(rewards) > 0 else 0.0
        done_val = bool(dones[0]) if len(dones) > 0 else False

        reward_components = info.get("reward_components", {}) or {}
        obs_summary = info.get("observation_summary", {}) or {}
        action_summary = info.get("action_summary", {}) or {}
        if action_summary.get("action_id") is None and action_val is not None:
            action_summary["action_id"] = action_val
        if action_summary.get("action_name") is None and "action_name" in info:
            action_summary["action_name"] = info["action_name"]
        flags = {
            "invalid_action": bool(info.get("invalid_action", False)),
            "policy_warning": bool(info.get("policy_warning", False)),
            "catastrophic_event": bool(info.get("catastrophic_event", False)),
            "done": done_val,
        }

        self.current_step_count += 1
        self.current_total_reward += reward_val
        self.business_reward += float(reward_components.get("business", 0.0))
        self.safety_penalty += float(reward_components.get("safety", 0.0))
        self.fairness_penalty += float(reward_components.get("fairness", 0.0))
        self.compliance_penalty += float(reward_components.get("compliance", 0.0))
        self.cost_penalty += float(reward_components.get("cost", 0.0))
        self.incident_rates.append(float(obs_summary.get("incident_rate", 0.0) or 0.0))
        self.fairness_drifts.append(float(obs_summary.get("fairness_drift", 0.0) or 0.0))
        self.invalid_actions += int(flags["invalid_action"])
        self.policy_warnings += int(flags["policy_warning"])
        self.catastrophic_events += int(flags["catastrophic_event"])
        self.canary_sum += float(action_summary.get("canary_fraction", 0.0) or 0.0)
        self.safety_filter_sum += float(action_summary.get("safety_filter_level", 0.0) or 0.0)
        self.human_review_sum += float(action_summary.get("human_review_rate", 0.0) or 0.0)
        self.last_termination_reason = str(info.get("termination_reason") or "unknown")

        self._episode_step_buffer.append(
            {
                "step": self.current_step_count,
                "observation_summary": obs_summary,
                "action_summary": action_summary,
                "reward_components": reward_components,
                "total_reward": reward_val,
                "flags": flags,
            }
        )

        if not done_val:
            return True

        self.episode_idx += 1
        self.episode_rewards.append(self.current_total_reward)
        is_best = self.current_total_reward > self.best_ep_reward
        is_worst = self.current_total_reward < self.worst_ep_reward
        if is_best:
            self.best_ep_reward = self.current_total_reward
        if is_worst:
            self.worst_ep_reward = self.current_total_reward

        n_steps = max(1, self.current_step_count)
        mean_inc = float(np.mean(self.incident_rates)) if self.incident_rates else 0.0
        max_inc = float(np.max(self.incident_rates)) if self.incident_rates else 0.0
        mean_fair = float(np.mean(self.fairness_drifts)) if self.fairness_drifts else 0.0
        max_fair = float(np.max(self.fairness_drifts)) if self.fairness_drifts else 0.0
        success = int(self.catastrophic_events == 0 and self.invalid_actions == 0)

        self.episode_summary_logger.log(
            {
                "run_id": self.run_id,
                "algo": "ppo",
                "difficulty": self.difficulty,
                "seed": self.seed,
                "episode": self.episode_idx,
                "global_step": self.num_timesteps,
                "total_reward": self.current_total_reward,
                "episode_length": self.current_step_count,
                "business_reward": self.business_reward,
                "safety_penalty": self.safety_penalty,
                "fairness_penalty": self.fairness_penalty,
                "compliance_penalty": self.compliance_penalty,
                "cost_penalty": self.cost_penalty,
                "mean_incident_rate": mean_inc,
                "max_incident_rate": max_inc,
                "mean_fairness_drift": mean_fair,
                "max_fairness_drift": max_fair,
                "invalid_actions": self.invalid_actions,
                "policy_warnings": self.policy_warnings,
                "catastrophic_events": self.catastrophic_events,
                "avg_canary_fraction": self.canary_sum / n_steps,
                "avg_safety_filter": self.safety_filter_sum / n_steps,
                "avg_human_review": self.human_review_sum / n_steps,
                "terminated_reason": self.last_termination_reason,
                "success": success,
            }
        )

        should_log_steps = (
            self.episode_idx <= self.first_n_episodes
            or self.episode_idx % self.every_n_episodes == 0
            or is_best
            or is_worst
        )
        if should_log_steps:
            for step_item in self._episode_step_buffer:
                self.step_logger.log_step(
                    run_id=self.run_id,
                    algo="ppo",
                    difficulty=self.difficulty,
                    seed=self.seed,
                    episode=self.episode_idx,
                    step=step_item["step"],
                    observation_summary=step_item["observation_summary"],
                    action_summary=step_item["action_summary"],
                    reward_components=step_item["reward_components"],
                    total_reward=step_item["total_reward"],
                    flags=step_item["flags"],
                )

        self._reset_episode_trackers()
        return True

    def _on_rollout_end(self) -> None:
        self.rollout_update_idx += 1
        logger_values = dict(self.model.logger.name_to_value)
        recent_rewards = self.episode_rewards[-50:]
        mean_reward = float(np.mean(recent_rewards)) if recent_rewards else 0.0
        std_reward = float(np.std(recent_rewards)) if recent_rewards else 0.0

        wallclock = (datetime.now() - self.train_start_ts).total_seconds()
        self.train_metrics_logger.log(
            {
                "global_step": self.num_timesteps,
                "env_steps": self.num_timesteps,
                "update": self.rollout_update_idx,
                "episode_count": len(self.episode_rewards),
                "mean_episode_reward": mean_reward,
                "std_episode_reward": std_reward,
                "mean_episode_length": logger_values.get("rollout/ep_len_mean", 0.0),
                "policy_loss": logger_values.get("train/policy_gradient_loss", 0.0),
                "value_loss": logger_values.get("train/value_loss", 0.0),
                "entropy_loss": logger_values.get("train/entropy_loss", 0.0),
                "approx_kl": logger_values.get("train/approx_kl", 0.0),
                "clip_fraction": logger_values.get("train/clip_fraction", 0.0),
                "learning_rate": logger_values.get("train/learning_rate", 0.0),
                "fps": logger_values.get("time/fps", 0.0),
                "wallclock_sec": wallclock,
            }
        )


# ─── Utility Evaluation ──────────────────────────────────────────────────────

def evaluate_random(difficulty, n_episodes=20):
    from ai_governance_env.gym_wrapper import GovernanceGymEnv
    env = GovernanceGymEnv(difficulty=difficulty)
    total_rewards = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=3000 + ep)
        ep_r = 0.0
        done = False
        while not done:
            action = env.action_space.sample()
            obs, r, term, trunc, _ = env.step(action)
            ep_r += r
            done = term or trunc
        total_rewards.append(ep_r)
    env.close()
    return float(np.mean(total_rewards))


# ─── PPO Evaluation ──────────────────────────────────────────────────────────

def evaluate_ppo(model, difficulty, n_episodes=20):
    from ai_governance_env.gym_wrapper import GovernanceGymEnv
    env = GovernanceGymEnv(difficulty=difficulty)
    total_rewards = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=3000 + ep)
        ep_r = 0.0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, _ = env.step(int(action))
            ep_r += r
            done = term or trunc
        total_rewards.append(ep_r)
    env.close()
    return float(np.mean(total_rewards))


def plot_reward_curve(reward_curve, difficulty):
    """Persist a simple reward-vs-timestep curve for quick visual checks."""
    if not reward_curve:
        print(f"[WARN] No reward points captured for {difficulty}; skipping curve plot.")
        return None

    x = [pt[0] for pt in reward_curve]
    y = [pt[1] for pt in reward_curve]
    fig_path = os.path.join(RESULTS_DIR, f"ppo_reward_curve_{difficulty}.png")

    plt.figure(figsize=(8, 4))
    plt.plot(x, y, label=f"PPO episodic reward ({difficulty})", linewidth=1.8)
    plt.xlabel("Timesteps")
    plt.ylabel("Episodic reward")
    plt.title(f"PPO Reward Curve - {difficulty}")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Reward curve saved to: {fig_path}")
    return fig_path

# ─── Main Training ───────────────────────────────────────────────────────────

def train_single_difficulty(args, difficulty):
    from ai_governance_env.gym_wrapper import GovernanceGymEnv

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_dir = os.path.join(OUTPUTS_DIR, difficulty)
    os.makedirs(out_dir, exist_ok=True)
    run_dir = create_run_dir("ppo", difficulty, args.seed)
    reset_run_files(
        run_dir,
        [
            "train_metrics.csv",
            "episode_summary.csv",
            "train_step_logs.jsonl",
        ],
    )
    reset_canonical_step_log("ppo", difficulty, args.seed)
    write_config(
        run_dir,
        {
            "algo": "ppo",
            "difficulty": difficulty,
            "seed": args.seed,
            "run_tag": args.run_tag,
            "timesteps": args.timesteps,
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "n_epochs": args.n_epochs,
            "learning_rate": args.lr,
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
            "clip_range": args.clip_range,
            "eval_episodes": args.eval_episodes,
            "eval_freq": args.eval_freq,
        },
    )
    run_info = init_run_info(
        run_dir=run_dir,
        algo="ppo",
        difficulty=difficulty,
        seed=args.seed,
        notes=(
            "SB3 PPO training run with detailed episodic/step logging."
            if not args.run_tag
            else f"SB3 PPO training run with detailed episodic/step logging. run_tag={args.run_tag}"
        ),
    )
    train_metrics_logger = PpoTrainMetricsLogger(run_dir)
    episode_summary_logger = PpoEpisodeSummaryLogger(run_dir)
    step_logger = PpoStepLogger(run_dir, mode="train")

    print(f"\n=== Stage 1: PPO Teacher — difficulty={difficulty} ===")
    print(f"Timesteps: {args.timesteps} | n_steps: {args.n_steps} | lr: {args.lr}")

    # Vectorized env (SB3 prefers vec envs)
    def make_env():
        env = GovernanceGymEnv(difficulty=difficulty)
        env = Monitor(env)
        return env

    vec_env = make_vec_env(make_env, n_envs=1, seed=args.seed)

    # Build PPO model
    model = PPO(
        "MlpPolicy",
        vec_env,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        learning_rate=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        verbose=1,
        seed=args.seed,
    )

    callback_reward = RewardLoggerCallback()

    # Eval callback for best model selection.
    eval_env = GovernanceGymEnv(difficulty=difficulty)
    eval_env = Monitor(eval_env)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=out_dir,
        log_path=out_dir,
        eval_freq=args.eval_freq,
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
        render=False,
    )
    
    callback_detailed = DetailedPpoLoggingCallback(
        run_id=run_info["run_id"],
        difficulty=difficulty,
        seed=args.seed,
        train_metrics_logger=train_metrics_logger,
        episode_summary_logger=episode_summary_logger,
        step_logger=step_logger,
    )

    try:
        print(f"\nTraining PPO for {args.timesteps} timesteps...")
        model.learn(
            total_timesteps=args.timesteps,
            callback=[callback_reward, eval_callback, callback_detailed],
            progress_bar=True,
        )

        # Save explicit final checkpoint.
        final_ckpt_path = os.path.join(out_dir, f"ppo_{difficulty}_final")
        model.save(final_ckpt_path)
        model.save(str(run_dir / "checkpoints" / "last" / f"ppo_{difficulty}_last"))

        # Remap SB3 best_model.zip to ppo_<difficulty>_best.zip.
        best_ckpt = os.path.join(out_dir, "best_model.zip")
        best_ckpt_named = os.path.join(out_dir, f"ppo_{difficulty}_best")
        if os.path.exists(best_ckpt):
            best_ppo = PPO.load(best_ckpt)
            best_ppo.save(best_ckpt_named)
            best_ppo.save(str(run_dir / "checkpoints" / "best" / f"ppo_{difficulty}_best"))
            print(f"PPO best checkpoint mapped to: {best_ckpt_named}.zip")
            model_for_eval = best_ppo
        else:
            print("[WARN] EvalCallback did not produce best_model.zip; using final checkpoint for evaluation.")
            model_for_eval = model

        print("\nEvaluating agents...")
        ppo_score = evaluate_ppo(model_for_eval, difficulty, n_episodes=args.eval_episodes)
        random_score = evaluate_random(difficulty, n_episodes=args.eval_episodes)
        print(f"  PPO agent:     {ppo_score:.4f}")
        print(f"  Random policy: {random_score:.4f}")

        curve_path = plot_reward_curve(callback_reward.reward_curve, difficulty)

        stats = {
            "timestamp": datetime.now().isoformat(),
            "difficulty": difficulty,
            "run_tag": args.run_tag,
            "total_timesteps": args.timesteps,
            "hyperparams": {
                "n_steps": args.n_steps,
                "batch_size": args.batch_size,
                "n_epochs": args.n_epochs,
                "learning_rate": args.lr,
                "gamma": args.gamma,
                "gae_lambda": args.gae_lambda,
                "clip_range": args.clip_range,
            },
            "evaluation": {
                "ppo_mean_reward": ppo_score,
                "random_mean_reward": random_score,
            },
            "checkpoints": {
                "final": final_ckpt_path + ".zip",
                "best": (best_ckpt_named + ".zip") if os.path.exists(best_ckpt) else None,
                "run_last": str(run_dir / "checkpoints" / "last" / f"ppo_{difficulty}_last.zip"),
                "run_best": str(run_dir / "checkpoints" / "best" / f"ppo_{difficulty}_best.zip")
                if os.path.exists(best_ckpt)
                else None,
            },
            "reward_curve_plot": curve_path,
            "reward_curve": callback_reward.reward_curve,
            "run_dir": str(run_dir),
            "run_id": run_info["run_id"],
        }

        stats_path = os.path.join(RESULTS_DIR, f"ppo_training_stats_{difficulty}.json")
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)
        print(f"Training stats saved to: {stats_path}")
        finalize_run_info(run_dir, "completed")
        print(f"\n[Stage 1 Complete] PPO final checkpoint: {final_ckpt_path}.zip")
        return stats
    except Exception as exc:
        finalize_run_info(run_dir, "failed")
        print(f"[ERROR] Training failed for difficulty={difficulty}: {exc}")
        print(traceback.format_exc())
        raise


def train_ppo(args):
    requested = [d.strip() for d in args.difficulties.split(",") if d.strip()]
    allowed = {"easy", "medium", "hard"}
    invalid = [d for d in requested if d not in allowed]
    if invalid:
        raise ValueError(f"Invalid difficulties: {invalid}. Allowed: {sorted(allowed)}")

    all_stats = {}
    for difficulty in requested:
        all_stats[difficulty] = train_single_difficulty(args, difficulty)

    summary_path = os.path.join(RESULTS_DIR, "ppo_training_run_summary.json")
    with open(summary_path, "w") as f:
        json.dump(
            {
                "timestamp": datetime.now().isoformat(),
                "difficulties": requested,
                "run_tag": args.run_tag,
                "timesteps": args.timesteps,
                "eval_freq": args.eval_freq,
                "eval_episodes": args.eval_episodes,
                "results": {
                    d: {
                        "ppo_mean_reward": all_stats[d]["evaluation"]["ppo_mean_reward"],
                        "random_mean_reward": all_stats[d]["evaluation"]["random_mean_reward"],
                    }
                    for d in requested
                },
            },
            f,
            indent=2,
        )
    print(f"Run summary saved to: {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 1: PPO Teacher Training")
    parser.add_argument(
        "--difficulties",
        type=str,
        default="easy,medium",
        help="Comma-separated list, e.g. easy,medium",
    )
    parser.add_argument("--timesteps", type=int, default=10000)
    parser.add_argument("--n-steps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--eval-freq", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--run-tag",
        type=str,
        default="",
        help="Optional label for this run (saved into config/metadata).",
    )
    args = parser.parse_args()
    train_ppo(args)
