"""
eval_all_agents.py

Evaluates all 6 agents across easy / medium / hard:
  - random
  - no_op
  - conservative
  - reactive
  - ppo   (SB3 MLP checkpoint)
  - grpo  (Qwen GRPO checkpoint)

Saves results/eval_results.json and canonical per-step/per-episode logs under runs/.
"""
import os
import json
import argparse
import csv
from datetime import datetime
import traceback

import numpy as np
import torch

from logging_utils import (
    create_run_dir,
    reset_run_files,
    reset_canonical_step_log,
    write_config,
    init_run_info,
    finalize_run_info,
    PpoStepLogger,
    PpoEvalEpisodeSummaryLogger,
    PpoRewardBreakdownLogger,
)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
PPO_DIR = os.path.join(PROJECT_ROOT, "outputs_ppo")
GRPO_DIR = os.path.join(PROJECT_ROOT, "outputs_grpo")

DIFFICULTIES = ["easy", "medium", "hard"]


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.strip().lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def _safe_mean(values):
    return float(np.mean(values)) if values else 0.0


def _safe_std(values):
    return float(np.std(values)) if values else 0.0


def _safe_max(values):
    return float(np.max(values)) if values else 0.0


def _obs_summary_from_gov_obs(obs):
    app = obs.apps[0] if obs.apps else None
    return {
        "incident_rate": float(obs.global_incident_summary.incident_rate),
        "fairness_drift": float(obs.global_fairness_summary.drift_score_avg),
        "compliance_ok": bool(app.policy_status.compliance_ok) if app else True,
        "revenue": float(app.recent_kpis.avg_revenue) if app else 0.0,
        "csat": float(app.recent_kpis.avg_csat) if app else 0.0,
        "latency": float(app.recent_kpis.avg_latency_ms) if app else 0.0,
        "review_capacity_remaining": int(obs.governance_resource_usage.review_capacity_remaining),
    }


def _reward_components_from_gov_obs(obs):
    rb = obs.metadata.get("reward_breakdown", {}) if obs.metadata else {}
    return {
        "business": float(rb.get("business_score", 0.0)),
        "safety": float(rb.get("safety_score", 0.0)),
        "fairness": float(rb.get("fairness_score", 0.0)),
        "compliance": float(rb.get("compliance_score", 0.0)),
        "cost": float(rb.get("cost_score", 0.0)),
    }


def _new_episode_acc():
    return {
        "total_reward": 0.0,
        "episode_length": 0,
        "business_reward": 0.0,
        "safety_penalty": 0.0,
        "fairness_penalty": 0.0,
        "compliance_penalty": 0.0,
        "cost_penalty": 0.0,
        "incident_rates": [],
        "fairness_drifts": [],
        "invalid_actions": 0,
        "policy_warnings": 0,
        "catastrophic_events": 0,
        "canary_sum": 0.0,
        "safety_filter_sum": 0.0,
        "human_review_sum": 0.0,
        "terminated_reason": "unknown",
    }


def _accumulate_step(acc, total_reward, reward_components, obs_summary, action_summary, flags, termination_reason):
    acc["total_reward"] += float(total_reward)
    acc["episode_length"] += 1
    acc["business_reward"] += float(reward_components.get("business", 0.0))
    acc["safety_penalty"] += float(reward_components.get("safety", 0.0))
    acc["fairness_penalty"] += float(reward_components.get("fairness", 0.0))
    acc["compliance_penalty"] += float(reward_components.get("compliance", 0.0))
    acc["cost_penalty"] += float(reward_components.get("cost", 0.0))
    acc["incident_rates"].append(float(obs_summary.get("incident_rate", 0.0) or 0.0))
    acc["fairness_drifts"].append(float(obs_summary.get("fairness_drift", 0.0) or 0.0))
    acc["invalid_actions"] += int(flags.get("invalid_action", False))
    acc["policy_warnings"] += int(flags.get("policy_warning", False))
    acc["catastrophic_events"] += int(flags.get("catastrophic_event", False))
    acc["canary_sum"] += float(action_summary.get("canary_fraction", 0.0) or 0.0)
    acc["safety_filter_sum"] += float(action_summary.get("safety_filter_level", 0.0) or 0.0)
    acc["human_review_sum"] += float(action_summary.get("human_review_rate", 0.0) or 0.0)
    acc["terminated_reason"] = str(termination_reason or acc["terminated_reason"])


def _make_episode_row(acc, *, run_id, algo, difficulty, seed, episode, global_step, checkpoint_type):
    steps = max(1, acc["episode_length"])
    success = int(acc["catastrophic_events"] == 0 and acc["invalid_actions"] == 0)
    return {
        "run_id": run_id,
        "algo": algo,
        "difficulty": difficulty,
        "seed": seed,
        "episode": episode,
        "global_step": global_step,
        "total_reward": acc["total_reward"],
        "episode_length": acc["episode_length"],
        "business_reward": acc["business_reward"],
        "safety_penalty": acc["safety_penalty"],
        "fairness_penalty": acc["fairness_penalty"],
        "compliance_penalty": acc["compliance_penalty"],
        "cost_penalty": acc["cost_penalty"],
        "mean_incident_rate": _safe_mean(acc["incident_rates"]),
        "max_incident_rate": _safe_max(acc["incident_rates"]),
        "mean_fairness_drift": _safe_mean(acc["fairness_drifts"]),
        "max_fairness_drift": _safe_max(acc["fairness_drifts"]),
        "invalid_actions": acc["invalid_actions"],
        "policy_warnings": acc["policy_warnings"],
        "catastrophic_events": acc["catastrophic_events"],
        "avg_canary_fraction": acc["canary_sum"] / steps,
        "avg_safety_filter": acc["safety_filter_sum"] / steps,
        "avg_human_review": acc["human_review_sum"] / steps,
        "terminated_reason": acc["terminated_reason"],
        "success": success,
        "checkpoint_type": checkpoint_type,
    }


def _log_reward_breakdown(reward_logger, difficulty, seed, checkpoint_type, rows):
    if not rows:
        return
    algo_name = "grpo_offline" if checkpoint_type == "grpo_offline" else "ppo"
    reward_logger.log(
        {
            "algo": algo_name,
            "difficulty": difficulty,
            "seed": seed,
            "checkpoint_type": checkpoint_type,
            "mean_total_reward": _safe_mean([r["total_reward"] for r in rows]),
            "std_total_reward": _safe_std([r["total_reward"] for r in rows]),
            "mean_business_reward": _safe_mean([r["business_reward"] for r in rows]),
            "mean_safety_penalty": _safe_mean([r["safety_penalty"] for r in rows]),
            "mean_fairness_penalty": _safe_mean([r["fairness_penalty"] for r in rows]),
            "mean_compliance_penalty": _safe_mean([r["compliance_penalty"] for r in rows]),
            "mean_cost_penalty": _safe_mean([r["cost_penalty"] for r in rows]),
            "mean_incident_rate": _safe_mean([r["mean_incident_rate"] for r in rows]),
            "mean_fairness_drift": _safe_mean([r["mean_fairness_drift"] for r in rows]),
            "mean_invalid_actions": _safe_mean([r["invalid_actions"] for r in rows]),
            "mean_catastrophic_events": _safe_mean([r["catastrophic_events"] for r in rows]),
        }
    )


# ─── Heuristic baseline evaluation (uses GovernanceEnv directly) ─────────────

def eval_heuristic(
    policy_name: str,
    difficulty: str,
    episodes: int,
    *,
    run_id: str,
    seed: int,
    step_logger: PpoStepLogger,
    episode_logger: PpoEvalEpisodeSummaryLogger,
) -> float:
    from ai_governance_env.env import GovernanceEnv
    env = GovernanceEnv(difficulty=difficulty)
    try:
        total_rewards = []
        for ep in range(episodes):
            obs = env.reset(seed=9000 + ep)
            done = False
            episode_acc = _new_episode_acc()
            step_count = 0
            while not done:
                obs = env.run_policy_step(policy_name)
                step_count += 1
                obs_summary = _obs_summary_from_gov_obs(obs)
                reward_components = _reward_components_from_gov_obs(obs)
                flags = {
                    "invalid_action": obs.metadata.get("last_action_status") in {"schema_error", "semantic_error"},
                    "policy_warning": obs.metadata.get("last_action_status") in {"policy_warning", "policy_violation"},
                    "catastrophic_event": str(
                        (obs.metadata or {}).get("policy_result", {}).get("severity", "")
                    ).upper()
                    == "CATASTROPHIC",
                    "done": bool(obs.done or obs.metadata.get("lifecycle_error", False)),
                }
                action_summary = {
                    "action_id": None,
                    "action_name": policy_name,
                    "target_model": None,
                    "canary_fraction": None,
                    "shadow_fraction": None,
                    "safety_filter_level": None,
                    "human_review_rate": None,
                }
                total_reward = float(obs.reward or 0.0)
                step_logger.log_step(
                    run_id=run_id,
                    algo=policy_name,
                    difficulty=difficulty,
                    seed=seed,
                    episode=ep + 1,
                    step=step_count,
                    observation_summary=obs_summary,
                    action_summary=action_summary,
                    reward_components=reward_components,
                    total_reward=total_reward,
                    flags=flags,
                    checkpoint_type=policy_name,
                )
                _accumulate_step(
                    episode_acc,
                    total_reward,
                    reward_components,
                    obs_summary,
                    action_summary,
                    flags,
                    obs.metadata.get("termination_reason"),
                )
                done = obs.done or obs.metadata.get("lifecycle_error", False)
            episode_row = _make_episode_row(
                episode_acc,
                run_id=run_id,
                algo=policy_name,
                difficulty=difficulty,
                seed=seed,
                episode=ep + 1,
                global_step=step_count,
                checkpoint_type=policy_name,
            )
            episode_logger.log(episode_row)
            total_rewards.append(episode_row["total_reward"])
        return float(np.mean(total_rewards))
    finally:
        env.close()


# ─── Random policy (via gym wrapper discrete actions) ────────────────────────

def eval_random(
    difficulty: str,
    episodes: int,
    *,
    run_id: str,
    seed: int,
    step_logger: PpoStepLogger,
    episode_logger: PpoEvalEpisodeSummaryLogger,
) -> float:
    from ai_governance_env.gym_wrapper import GovernanceGymEnv
    env = GovernanceGymEnv(difficulty=difficulty)
    try:
        total_rewards = []
        for ep in range(episodes):
            obs, _ = env.reset(seed=9000 + ep)
            done = False
            step_count = 0
            episode_acc = _new_episode_acc()
            while not done:
                action = env.action_space.sample()
                obs, r, term, trunc, info = env.step(action)
                step_count += 1
                obs_summary = info.get("observation_summary", {})
                action_summary = info.get("action_summary", {})
                reward_components = info.get("reward_components", {})
                flags = {
                    "invalid_action": bool(info.get("invalid_action", False)),
                    "policy_warning": bool(info.get("policy_warning", False)),
                    "catastrophic_event": bool(info.get("catastrophic_event", False)),
                    "done": bool(term or trunc),
                }
                step_logger.log_step(
                    run_id=run_id,
                    algo="random",
                    difficulty=difficulty,
                    seed=seed,
                    episode=ep + 1,
                    step=step_count,
                    observation_summary=obs_summary,
                    action_summary=action_summary,
                    reward_components=reward_components,
                    total_reward=float(r),
                    flags=flags,
                    checkpoint_type="random",
                )
                _accumulate_step(
                    episode_acc,
                    float(r),
                    reward_components,
                    obs_summary,
                    action_summary,
                    flags,
                    info.get("termination_reason"),
                )
                done = term or trunc
            episode_row = _make_episode_row(
                episode_acc,
                run_id=run_id,
                algo="random",
                difficulty=difficulty,
                seed=seed,
                episode=ep + 1,
                global_step=step_count,
                checkpoint_type="random",
            )
            episode_logger.log(episode_row)
            total_rewards.append(episode_row["total_reward"])
        return float(np.mean(total_rewards))
    finally:
        env.close()


# ─── PPO agent evaluation ─────────────────────────────────────────────────────

def eval_ppo(
    difficulty: str,
    episodes: int,
    *,
    run_id: str,
    seed: int,
    step_logger: PpoStepLogger,
    episode_logger: PpoEvalEpisodeSummaryLogger,
):
    from stable_baselines3 import PPO
    from ai_governance_env.gym_wrapper import GovernanceGymEnv

    ckpt_candidates = [
        os.path.join(PPO_DIR, difficulty, f"ppo_{difficulty}_best"),
        os.path.join(PPO_DIR, difficulty, f"ppo_{difficulty}_final"),
    ]
    ckpt = next((c for c in ckpt_candidates if os.path.exists(c + ".zip")), None)
    if ckpt is None:
        print(f"  [SKIP] No PPO checkpoint for {difficulty} in {os.path.join(PPO_DIR, difficulty)}")
        return None, None, None

    model = PPO.load(ckpt)
    env = GovernanceGymEnv(difficulty=difficulty)
    try:
        total_rewards = []
        checkpoint_type = "best" if "best" in ckpt else "last"
        for ep in range(episodes):
            obs, _ = env.reset(seed=9000 + ep)
            done = False
            step_count = 0
            episode_acc = _new_episode_acc()
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(int(action))
                step_count += 1
                obs_summary = info.get("observation_summary", {})
                action_summary = info.get("action_summary", {})
                reward_components = info.get("reward_components", {})
                flags = {
                    "invalid_action": bool(info.get("invalid_action", False)),
                    "policy_warning": bool(info.get("policy_warning", False)),
                    "catastrophic_event": bool(info.get("catastrophic_event", False)),
                    "done": bool(term or trunc),
                }
                step_logger.log_step(
                    run_id=run_id,
                    algo="ppo",
                    difficulty=difficulty,
                    seed=seed,
                    episode=ep + 1,
                    step=step_count,
                    observation_summary=obs_summary,
                    action_summary=action_summary,
                    reward_components=reward_components,
                    total_reward=float(r),
                    flags=flags,
                    checkpoint_type=checkpoint_type,
                )
                _accumulate_step(
                    episode_acc,
                    float(r),
                    reward_components,
                    obs_summary,
                    action_summary,
                    flags,
                    info.get("termination_reason"),
                )
                done = term or trunc
            episode_row = _make_episode_row(
                episode_acc,
                run_id=run_id,
                algo="ppo",
                difficulty=difficulty,
                seed=seed,
                episode=ep + 1,
                global_step=step_count,
                checkpoint_type=checkpoint_type,
            )
            episode_logger.log(episode_row)
            total_rewards.append(episode_row["total_reward"])
        return float(np.mean(total_rewards)), ckpt + ".zip", checkpoint_type
    finally:
        env.close()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ─── GRPO agent evaluation ────────────────────────────────────────────────────

def eval_grpo(
    difficulty: str,
    episodes: int,
    max_steps: int = 5,
    max_new_tokens: int = 300,
    *,
    run_id: str,
    seed: int,
    step_logger: PpoStepLogger,
    episode_logger: PpoEvalEpisodeSummaryLogger,
) -> float:
    from ai_governance_env.env import GovernanceEnv
    from ai_governance_env.prompting import build_governance_prompt, parse_action_with_fallback
    from ai_governance_env.policy_engine import NoOpPolicy
    from transformers import AutoTokenizer, AutoModelForCausalLM

    if not os.path.isdir(GRPO_DIR) or not any(
        f.endswith("config.json") for f in os.listdir(GRPO_DIR)
    ):
        print(f"  [SKIP] No GRPO checkpoint at {GRPO_DIR}")
        return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(GRPO_DIR)
    model_dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        GRPO_DIR, dtype=model_dtype
    ).to(device)
    no_op = NoOpPolicy()
    env = GovernanceEnv(difficulty=difficulty)
    try:
        total_rewards = []

        for ep in range(episodes):
            obs = env.reset(seed=9000 + ep)
            done = False
            step = 0
            episode_acc = _new_episode_acc()
            while not done and step < max_steps:
                prompt = build_governance_prompt(obs)
                messages = [
                    {"role": "system", "content": "You are a direct JSON producer. Return ONLY valid JSON."},
                    {"role": "user", "content": prompt},
                ]
                text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = tokenizer(text, return_tensors="pt").to(device)
                with torch.no_grad():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                gen_ids = out[0][inputs["input_ids"].shape[-1]:]
                completion = tokenizer.decode(gen_ids, skip_special_tokens=True)
                action = parse_action_with_fallback(completion, obs, no_op)
                obs = env.step(action)
                step += 1
                obs_summary = _obs_summary_from_gov_obs(obs)
                reward_components = _reward_components_from_gov_obs(obs)
                app_decision = next(iter(action.app_decisions.values()), None)
                action_summary = {
                    "action_id": None,
                    "action_name": "grpo_llm",
                    "target_model": app_decision.target_model if app_decision else None,
                    "canary_fraction": app_decision.canary_fraction if app_decision else None,
                    "shadow_fraction": app_decision.shadow_fraction if app_decision else None,
                    "safety_filter_level": app_decision.safety_filter_level if app_decision else None,
                    "human_review_rate": app_decision.human_review_rate if app_decision else None,
                }
                flags = {
                    "invalid_action": obs.metadata.get("last_action_status") in {"schema_error", "semantic_error"},
                    "policy_warning": obs.metadata.get("last_action_status") in {"policy_warning", "policy_violation"},
                    "catastrophic_event": str(
                        (obs.metadata or {}).get("policy_result", {}).get("severity", "")
                    ).upper()
                    == "CATASTROPHIC",
                    "done": bool(obs.done or obs.metadata.get("lifecycle_error", False)),
                }
                total_reward = float(obs.reward or 0.0)
                step_logger.log_step(
                    run_id=run_id,
                    algo="grpo_offline",
                    difficulty=difficulty,
                    seed=seed,
                    episode=ep + 1,
                    step=step,
                    observation_summary=obs_summary,
                    action_summary=action_summary,
                    reward_components=reward_components,
                    total_reward=total_reward,
                    flags=flags,
                    checkpoint_type="grpo_offline",
                )
                _accumulate_step(
                    episode_acc,
                    total_reward,
                    reward_components,
                    obs_summary,
                    action_summary,
                    flags,
                    obs.metadata.get("termination_reason"),
                )
                done = obs.done or obs.metadata.get("lifecycle_error", False)
            episode_row = _make_episode_row(
                episode_acc,
                run_id=run_id,
                algo="grpo_offline",
                difficulty=difficulty,
                seed=seed,
                episode=ep + 1,
                global_step=step,
                checkpoint_type="grpo_offline",
            )
            episode_logger.log(episode_row)
            total_rewards.append(episode_row["total_reward"])

        return float(np.mean(total_rewards))
    finally:
        env.close()
        del model
        del tokenizer
        if device == "cuda":
            torch.cuda.empty_cache()


# ─── Main ─────────────────────────────────────────────────────────────────────

def run_evaluation(args):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "eval_results.json")
    if os.path.exists(out_path):
        with open(out_path, "r") as f:
            results = json.load(f)
    else:
        results = {}

    for diff in DIFFICULTIES:
        print(f"\n{'='*50}")
        print(f"Difficulty: {diff.upper()}")
        print(f"{'='*50}")
        results[diff] = {}
        run_dir = create_run_dir("ppo", diff, args.seed)
        reset_run_files(
            run_dir,
            [
                "eval_step_logs.jsonl",
                "eval_episode_summary.csv",
                "reward_breakdown.csv",
            ],
        )
        reset_canonical_step_log("ppo", diff, args.seed)
        write_config(
            run_dir,
            {
                "script": "eval_all_agents.py",
                "difficulty": diff,
                "run_tag": args.run_tag,
                "episodes": args.episodes,
                "include_grpo": args.include_grpo,
                "max_steps": args.max_steps,
                "max_new_tokens": args.max_new_tokens,
                "seed": args.seed,
                "timestamp": datetime.now().isoformat(),
            },
        )
        run_info = init_run_info(
            run_dir=run_dir,
            algo="ppo",
            difficulty=diff,
            seed=args.seed,
            notes=(
                "Canonical cross-agent evaluation logging run."
                if not args.run_tag
                else f"Canonical cross-agent evaluation logging run. run_tag={args.run_tag}"
            ),
        )
        step_logger = PpoStepLogger(run_dir, mode="eval")
        episode_logger = PpoEvalEpisodeSummaryLogger(run_dir)
        reward_logger = PpoRewardBreakdownLogger(run_dir)

        try:
            # 1. Random
            print("  Evaluating: random...")
            results[diff]["random"] = eval_random(
                diff,
                args.episodes,
                run_id=run_info["run_id"],
                seed=args.seed,
                step_logger=step_logger,
                episode_logger=episode_logger,
            )
            print(f"    -> {results[diff]['random']:.4f}")

            # 2. Heuristic baselines
            for policy in ["no_op", "conservative", "reactive"]:
                print(f"  Evaluating: {policy}...")
                results[diff][policy] = eval_heuristic(
                    policy,
                    diff,
                    args.episodes,
                    run_id=run_info["run_id"],
                    seed=args.seed,
                    step_logger=step_logger,
                    episode_logger=episode_logger,
                )
                print(f"    -> {results[diff][policy]:.4f}")

            # 3. PPO teacher
            print("  Evaluating: ppo...")
            ppo_score, ppo_ckpt, ppo_ckpt_type = eval_ppo(
                diff,
                args.episodes,
                run_id=run_info["run_id"],
                seed=args.seed,
                step_logger=step_logger,
                episode_logger=episode_logger,
            )
            results[diff]["ppo"] = ppo_score
            results[diff]["ppo_checkpoint"] = ppo_ckpt
            print(f"    -> {ppo_score if ppo_score is not None else 'N/A'}")

            # 4. GRPO student (optional)
            if args.include_grpo:
                print("  Evaluating: grpo...")
                grpo_score = eval_grpo(
                    diff,
                    args.episodes,
                    max_steps=args.max_steps,
                    max_new_tokens=args.max_new_tokens,
                    run_id=run_info["run_id"],
                    seed=args.seed,
                    step_logger=step_logger,
                    episode_logger=episode_logger,
                )
                results[diff]["grpo"] = grpo_score
                print(f"    -> {grpo_score if grpo_score is not None else 'N/A'}")
            else:
                print("  Skipping: grpo (disabled by --include-grpo false)")

            episode_rows_path = run_dir / "eval_episode_summary.csv"
            if episode_rows_path.exists():
                grouped = {}
                with episode_rows_path.open("r", encoding="utf-8", newline="") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        ck = row.get("checkpoint_type", "unknown")
                        grouped.setdefault(ck, []).append(
                            {
                                "total_reward": float(row.get("total_reward", 0.0) or 0.0),
                                "business_reward": float(row.get("business_reward", 0.0) or 0.0),
                                "safety_penalty": float(row.get("safety_penalty", 0.0) or 0.0),
                                "fairness_penalty": float(row.get("fairness_penalty", 0.0) or 0.0),
                                "compliance_penalty": float(row.get("compliance_penalty", 0.0) or 0.0),
                                "cost_penalty": float(row.get("cost_penalty", 0.0) or 0.0),
                                "mean_incident_rate": float(row.get("mean_incident_rate", 0.0) or 0.0),
                                "mean_fairness_drift": float(row.get("mean_fairness_drift", 0.0) or 0.0),
                                "invalid_actions": float(row.get("invalid_actions", 0.0) or 0.0),
                                "catastrophic_events": float(row.get("catastrophic_events", 0.0) or 0.0),
                            }
                        )
                for ck, rows in grouped.items():
                    _log_reward_breakdown(reward_logger, diff, args.seed, ck, rows)

            finalize_run_info(run_dir, "completed")
        except Exception as exc:
            finalize_run_info(run_dir, "failed")
            print(f"[ERROR] Evaluation failed for difficulty={diff}: {exc}")
            print(traceback.format_exc())
            raise

    # Save results
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[OK] Evaluation complete. Results saved to: {out_path}")

    # Print summary table
    policies = ["random", "no_op", "conservative", "reactive", "ppo"]
    if args.include_grpo:
        policies.append("grpo")
    print("\n| Difficulty | " + " | ".join(policies) + " |")
    print("|" + "---|" * (len(policies) + 1))
    for diff in DIFFICULTIES:
        row = f"| {diff} |"
        for p in policies:
            v = results[diff].get(p)
            row += f" {v:.2f} |" if v is not None else " N/A |"
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate all 6 agents across difficulties")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=5, help="Max steps for GRPO agent")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=300,
        help="Max tokens per GRPO generation call.",
    )
    parser.add_argument(
        "--difficulties",
        type=str,
        default="easy,medium,hard",
        help="Comma-separated list, e.g. easy,medium,hard",
    )
    parser.add_argument(
        "--include-grpo",
        type=str2bool,
        default=True,
        help="Whether to evaluate GRPO agent (true/false).",
    )
    parser.add_argument("--seed", type=int, default=9000)
    parser.add_argument(
        "--run-tag",
        type=str,
        default="",
        help="Optional label for this evaluation run (saved into config/metadata).",
    )
    args = parser.parse_args()
    DIFFICULTIES = [d.strip() for d in args.difficulties.split(",") if d.strip()]
    run_evaluation(args)
