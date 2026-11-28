"""
generate_ppo_trajectories.py

Rolls out the trained PPO teacher to produce a JSONL dataset of trajectories
for offline GRPO training (Stage 2).

Each record:
  {
    "prompt": "<serialized GovernanceObservation text>",
    "completion": "<GovernanceAction JSON>",
    "reward": <float episode_return>,
    "difficulty": "easy"|"medium"|"hard",
    "group_id": "<difficulty>_seed_<N>",
    "episode_return": <float>,
    "seed": <int>
  }

Groups: K episodes per seed pattern share the same group_id so GRPO can 
compute relative advantages within the group.
"""
import os
import json
import argparse
from datetime import datetime
import traceback

import numpy as np
from stable_baselines3 import PPO

from logging_utils import (
    create_run_dir,
    reset_run_files,
    write_config,
    init_run_info,
    finalize_run_info,
    write_trajectories_manifest,
)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs_ppo")


def generate_trajectories(args):
    from ai_governance_env.gym_wrapper import GovernanceGymEnv, build_action_template, ACTION_NAMES
    from ai_governance_env.prompting import serialize_observation

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "ppo_trajectories.jsonl")

    # Clear previous run
    if args.fresh and os.path.exists(out_path):
        os.remove(out_path)
        print(f"Cleared previous trajectories at {out_path}")

    difficulties = [d.strip() for d in args.difficulties.split(",") if d.strip()]
    if not difficulties:
        raise ValueError("No valid difficulties provided.")
    if args.episodes % args.group_size != 0:
        raise ValueError(
            f"--episodes ({args.episodes}) must be divisible by --group-size ({args.group_size})"
        )
    run_difficulty = difficulties[0] if len(difficulties) == 1 else "mixed"
    run_dir = create_run_dir("grpo_offline", run_difficulty, args.seed_base)
    reset_run_files(
        run_dir,
        [
            "trajectories_manifest.json",
        ],
    )
    write_config(
        run_dir,
        {
            "script": "generate_ppo_trajectories.py",
            "run_tag": args.run_tag,
            "source": "ppo_generated_trajectories",
            "difficulties": difficulties,
            "episodes_per_difficulty": args.episodes,
            "group_size": args.group_size,
            "seed_base": args.seed_base,
            "fresh": bool(args.fresh),
        },
    )
    run_info = init_run_info(
        run_dir=run_dir,
        algo="grpo_offline",
        difficulty=run_difficulty,
        seed=args.seed_base,
        notes=(
            "PPO trajectories export for offline GRPO."
            if not args.run_tag
            else f"PPO trajectories export for offline GRPO. run_tag={args.run_tag}"
        ),
    )

    total_records = 0
    source_runs = []
    try:
        for diff in difficulties:
            ckpt_path = os.path.join(OUTPUTS_DIR, diff, f"ppo_{diff}_best")
            if not os.path.exists(ckpt_path + ".zip"):
                print(f"[WARN] No best PPO checkpoint found for difficulty={diff} at {ckpt_path}.zip — skipping.")
                continue

            source_runs.append(ckpt_path + ".zip")
            print(f"\n--- Generating trajectories: difficulty={diff} episodes={args.episodes} ---")
            model = PPO.load(ckpt_path)
            env = GovernanceGymEnv(difficulty=diff)

            group_count = args.episodes // args.group_size
            records_for_diff = []

            for g in range(group_count):
                group_id = f"{diff}_group_{g}"

                for k in range(args.group_size):
                    seed = args.seed_base + g * 100 + k
                    obs_raw, _ = env.reset(seed=seed)
                    gov_obs = env._env._build_observation()
                    prompt_text = serialize_observation(gov_obs)

                    ep_reward = 0.0
                    step_count = 0
                    done = False
                    last_action_json = None
                    last_gov_obs = gov_obs
                    trajectory_steps = []

                    while not done:
                        action_id, _ = model.predict(obs_raw, deterministic=True)
                        action_id = int(action_id)
                        gov_action = build_action_template(action_id, last_gov_obs)
                        last_action_json = gov_action.model_dump_json(indent=2)

                        obs_raw, r, term, trunc, info = env.step(action_id)
                        step_count += 1
                        done = term or trunc
                        ep_reward += float(r)

                        trajectory_steps.append(
                            {
                                "step": step_count,
                                "observation_summary": info.get("observation_summary", {}),
                                "action_summary": info.get("action_summary", {}),
                                "reward_components": info.get("reward_components", {}),
                                "total_reward": float(r),
                                "done": bool(done),
                            }
                        )

                        if not done:
                            last_gov_obs = env._env._build_observation()

                    final_step = trajectory_steps[-1] if trajectory_steps else {}
                    records_for_diff.append(
                        {
                            "prompt_text": prompt_text,
                            "action_json": last_action_json,
                            "episode_return": ep_reward,
                            "difficulty": diff,
                            "group_id": group_id,
                            "seed": seed,
                            "steps": step_count,
                            "source_ppo_checkpoint": ckpt_path + ".zip",
                            "trajectory_steps": trajectory_steps,
                            "final_observation_summary": final_step.get("observation_summary", {}),
                            "final_action_summary": final_step.get("action_summary", {}),
                            "final_reward_components": final_step.get("reward_components", {}),
                            "done": bool(final_step.get("done", True)),
                        }
                    )

            with open(out_path, "a", encoding="utf-8") as f:
                for rec in records_for_diff:
                    grpo_record = {
                        "prompt": rec["prompt_text"],
                        "completion": rec["action_json"],
                        "reward": float(rec["episode_return"]),
                        "difficulty": rec["difficulty"],
                        "group_id": rec["group_id"],
                        "episode_return": float(rec["episode_return"]),
                        "seed": rec["seed"],
                        "steps": rec["steps"],
                        "source_ppo_checkpoint": rec["source_ppo_checkpoint"],
                        "observation_summary": rec["final_observation_summary"],
                        "chosen_action": rec["final_action_summary"],
                        "reward_components": rec["final_reward_components"],
                        "total_reward": float(rec["episode_return"]),
                        "done": rec["done"],
                        "trajectory_steps": rec["trajectory_steps"],
                    }
                    f.write(json.dumps(grpo_record) + "\n")
                    total_records += 1

            env.close()
            rewards_arr = [r["episode_return"] for r in records_for_diff]
            print(
                f"  Written {len(records_for_diff)} records | "
                f"mean_return={np.mean(rewards_arr):.3f} | std={np.std(rewards_arr):.3f}"
            )

        print(f"\n[Trajectory Generation Complete]")
        print(f"Total records: {total_records}")
        print(f"Dataset saved to: {out_path}")

        manifest = {
            "source": "ppo_generated_trajectories",
            "difficulties": difficulties,
            "num_episodes": args.episodes * len(difficulties),
            "group_size": args.group_size,
            "num_generations_per_group": args.group_size,
            "source_runs": source_runs,
        }
        write_trajectories_manifest(run_dir, manifest)

        manifest_path = os.path.join(RESULTS_DIR, "trajectory_manifest.json")
        with open(manifest_path, "w") as f:
            json.dump(
                {
                    "timestamp": datetime.now().isoformat(),
                    "run_tag": args.run_tag,
                    "difficulties": difficulties,
                    "episodes_per_difficulty": args.episodes,
                    "group_size": args.group_size,
                    "total_records": total_records,
                    "output": out_path,
                    "run_dir": str(run_dir),
                    "run_id": run_info["run_id"],
                },
                f,
                indent=2,
            )
        print(f"Manifest saved to: {manifest_path}")
        finalize_run_info(run_dir, "completed")
    except Exception as exc:
        finalize_run_info(run_dir, "failed")
        print(f"[ERROR] Trajectory generation failed: {exc}")
        print(traceback.format_exc())
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate PPO trajectories for offline GRPO")
    parser.add_argument("--difficulties", type=str, default="easy,medium",
                        help="Comma-separated list: easy,medium,hard")
    parser.add_argument("--episodes", type=int, default=120,
                        help="Total episodes per difficulty")
    parser.add_argument("--group-size", type=int, default=4,
                        help="Episodes per GRPO group (K). episodes must be divisible by K.")
    parser.add_argument("--seed-base", type=int, default=5000)
    parser.add_argument(
        "--run-tag",
        type=str,
        default="",
        help="Optional label for this trajectory export run.",
    )
    parser.add_argument("--fresh", action="store_true", default=False,
                        help="Clear existing trajectories before generating")
    args = parser.parse_args()
    generate_trajectories(args)
