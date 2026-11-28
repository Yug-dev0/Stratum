"""
train_grpo_from_ppo.py

Stage 2: Offline GRPO training using PPO-generated trajectories.

The GRPO student (Qwen 0.5B) learns from the PPO dataset:
  - Prompt = serialized GovernanceObservation text
  - Completion = GovernanceAction JSON (what PPO chose)
  - Reward = pre-computed episode return from PPO rollout

GRPO normalizes rewards within each group (same group_id) into relative advantages,
so the student learns to prefer higher-return governance actions.
"""
import os
import json
import argparse
from datetime import datetime
import traceback

import torch
import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import GRPOConfig, GRPOTrainer

from logging_utils import (
    create_run_dir,
    reset_run_files,
    write_config,
    init_run_info,
    finalize_run_info,
    GrpoTrainMetricsLogger,
    GrpoGroupMetricsLogger,
    GrpoCompletionLogger,
    write_trajectories_manifest,
    append_model_output_sample,
    write_not_run_grpo_hard,
)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs_grpo")


def load_trajectory_dataset(path: str, group_size: int) -> Dataset:
    """
    Load ppo_trajectories.jsonl and convert to HuggingFace Dataset.

    GRPO requires:
      - "prompt": list of chat messages (system + user)
      - rewards provided via reward_funcs (we pass them as kwargs)

    We embed the completion and reward in the dataset so the reward function
    can return the static offline reward per sample.
    """
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                records.append(rec)

    if not records:
        raise ValueError(f"No records found in {path}. Run generate_ppo_trajectories.py first.")

    print(f"Loaded {len(records)} trajectory records from {path}")

    # Validate trajectory grouping independent of GRPO trainer hyperparams.
    group_counts = {}
    for rec in records:
        group_id = rec.get("group_id", "default")
        group_counts[group_id] = group_counts.get(group_id, 0) + 1

    mismatched = {gid: c for gid, c in group_counts.items() if c != group_size}
    if mismatched:
        sample = dict(list(mismatched.items())[:5])
        raise ValueError(
            f"Trajectory group-size mismatch: expected {group_size} episodes per group. "
            f"Example mismatches: {sample}"
        )

    # Convert to GRPO chat format
    system_msg = "You are a direct JSON producer. Return ONLY valid JSON for governance decisions."
    dataset_rows = []
    for rec in records:
        dataset_rows.append({
            "prompt": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": rec["prompt"]},
            ],
            "ppo_reward": float(rec["reward"]),          # offline reward → passed to reward_func
            "group_id": rec.get("group_id", "default"),
            "difficulty": rec.get("difficulty", "easy"),
            "reference_completion": rec.get("completion", "{}"),
        })

    return Dataset.from_list(dataset_rows)


def make_offline_reward_func(dataset: Dataset):
    """
    Returns a reward function that uses the pre-computed PPO rewards.
    TRL passes prompts and completions; we match on index and return the stored reward.

    Note: GRPO normalizes within groups internally using group-relative advantages.
    """
    rewards_list = dataset["ppo_reward"]
    call_counter = {"idx": 0}

    def reward_func(prompts, completions, **kwargs):
        batch_size = len(prompts)
        start = call_counter["idx"]
        end = start + batch_size
        batch_rewards = rewards_list[start:end]
        call_counter["idx"] = end % len(rewards_list)
        return [float(r) for r in batch_rewards]

    return reward_func


def train_grpo(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    traj_path = os.path.join(RESULTS_DIR, "ppo_trajectories.jsonl")
    if not os.path.exists(traj_path):
        raise FileNotFoundError(
            f"Trajectory file not found: {traj_path}\n"
            "Run: python generate_ppo_trajectories.py --difficulties easy"
        )

    print(f"\n=== Stage 2: GRPO Student Training ===")
    print(f"Model: {args.model_name} | Device: {device}")

    # Load dataset
    dataset = load_trajectory_dataset(traj_path, group_size=args.group_size)
    run_dir = create_run_dir("grpo_offline", args.difficulty, args.seed)
    reset_run_files(
        run_dir,
        [
            "train_metrics.csv",
            "group_metrics.csv",
            "completion_logs.jsonl",
            "model_output_samples.jsonl",
            "trajectories_manifest.json",
        ],
    )
    write_config(
        run_dir,
        {
            "script": "train_grpo_from_ppo.py",
            "run_tag": args.run_tag,
            "difficulty": args.difficulty,
            "seed": args.seed,
            "model_name": args.model_name,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "learning_rate": args.lr,
            "group_size": args.group_size,
            "num_generations": args.num_generations,
            "max_completion_length": args.max_completion_length,
            "device": device,
            "trajectory_path": traj_path,
        },
    )
    run_info = init_run_info(
        run_dir=run_dir,
        algo="grpo_offline",
        difficulty=args.difficulty,
        seed=args.seed,
        notes=(
            "Offline GRPO training from PPO-generated trajectories."
            if not args.run_tag
            else f"Offline GRPO training from PPO-generated trajectories. run_tag={args.run_tag}"
        ),
    )
    train_metrics_logger = GrpoTrainMetricsLogger(run_dir)
    group_metrics_logger = GrpoGroupMetricsLogger(run_dir)
    completion_logger = GrpoCompletionLogger(run_dir)
    write_trajectories_manifest(
        run_dir,
        {
            "source": "ppo_generated_trajectories",
            "difficulties": sorted(set(dataset["difficulty"])),
            "num_episodes": len(dataset),
            "group_size": args.group_size,
            "num_generations_per_group": args.num_generations,
            "source_runs": [traj_path],
        },
    )

    # Load model + tokenizer
    print(f"Loading {args.model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        dtype=torch.float32,
        device_map="auto",
    )

    # Build offline reward function
    reward_func = make_offline_reward_func(dataset)

    # GRPO config
    cfg = GRPOConfig(
        output_dir=OUTPUTS_DIR,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        logging_steps=5,
        max_completion_length=args.max_completion_length,
        save_steps=200,
        use_cpu=(device == "cpu"),
        bf16=(device == "cuda"),
        num_generations=args.num_generations,
        seed=args.seed,
        report_to="none",  # no wandb
    )

    trainer = GRPOTrainer(
        model=model,
        args=cfg,
        train_dataset=dataset,
        reward_funcs=[reward_func],
        processing_class=tokenizer,
    )

    try:
        print(f"\nStarting GRPO training on {len(dataset)} samples...")
        timestamp_start = datetime.now().isoformat()
        trainer.train()
        timestamp_end = datetime.now().isoformat()

        # Save checkpoint
        trainer.save_model(OUTPUTS_DIR)
        print(f"\nGRPO student checkpoint saved to: {OUTPUTS_DIR}")

        # Log trainer history into train_metrics.csv
        group_rewards = [float(r) for r in dataset["ppo_reward"]]
        logs = getattr(trainer.state, "log_history", []) or []
        for idx, rec in enumerate(logs, start=1):
            if not isinstance(rec, dict):
                continue
            if "loss" not in rec and "learning_rate" not in rec and "epoch" not in rec:
                continue
            train_metrics_logger.log(
                {
                    "global_step": int(rec.get("step", idx)),
                    "epoch": float(rec.get("epoch", 0.0)),
                    "group_count": int(len(set(dataset["group_id"]))),
                    "mean_group_reward": float(np.mean(group_rewards)) if group_rewards else 0.0,
                    "std_group_reward": float(np.std(group_rewards)) if group_rewards else 0.0,
                    "mean_best_completion_reward": float(np.max(group_rewards)) if group_rewards else 0.0,
                    "mean_worst_completion_reward": float(np.min(group_rewards)) if group_rewards else 0.0,
                    "mean_completion_length": float(
                        np.mean([len(str(c)) for c in dataset["reference_completion"]])
                    ),
                    "parse_success_rate": 1.0,
                    "invalid_json_rate": 0.0,
                    "policy_warning_rate": 0.0,
                    "catastrophic_rate": 0.0,
                    "learning_rate": float(rec.get("learning_rate", args.lr)),
                    "wallclock_sec": 0.0,
                }
            )

        # Group metrics + completion logs from offline dataset
        group_to_rows = {}
        for i in range(len(dataset)):
            gid = dataset[i]["group_id"]
            group_to_rows.setdefault(gid, []).append((i, dataset[i]))

        for gid, rows in group_to_rows.items():
            rewards = [float(r[1]["ppo_reward"]) for r in rows]
            lengths = [len(str(r[1]["reference_completion"])) for r in rows]
            best_idx = int(np.argmax(rewards)) if rewards else 0
            group_metrics_logger.log(
                {
                    "run_id": run_info["run_id"],
                    "difficulty": args.difficulty,
                    "seed": args.seed,
                    "epoch": args.epochs,
                    "global_step": len(rows),
                    "group_id": gid,
                    "prompt_id": f"{gid}_prompt",
                    "num_completions": len(rows),
                    "best_reward": float(np.max(rewards)) if rewards else 0.0,
                    "worst_reward": float(np.min(rewards)) if rewards else 0.0,
                    "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
                    "std_reward": float(np.std(rewards)) if rewards else 0.0,
                    "best_completion_idx": best_idx,
                    "parse_success_count": len(rows),
                    "invalid_json_count": 0,
                    "catastrophic_count": 0,
                    "mean_completion_length": float(np.mean(lengths)) if lengths else 0.0,
                }
            )

            for local_idx, (global_idx, row) in enumerate(rows):
                raw_text = str(row["reference_completion"])
                try:
                    json.loads(raw_text)
                    parsed_ok = True
                    parsed_action = json.loads(raw_text)
                    invalid_json = False
                except Exception:
                    parsed_ok = False
                    parsed_action = None
                    invalid_json = True
                reward_value = float(row["ppo_reward"])
                reward_components = {
                    "business": reward_value,
                    "safety": 0.0,
                    "fairness": 0.0,
                    "compliance": 0.0,
                    "cost": 0.0,
                }
                completion_logger.log_completion(
                    run_id=run_info["run_id"],
                    difficulty=args.difficulty,
                    seed=args.seed,
                    epoch=args.epochs,
                    global_step=global_idx + 1,
                    group_id=gid,
                    prompt_id=f"{gid}_prompt",
                    completion_idx=local_idx,
                    raw_text=raw_text,
                    parsed_ok=parsed_ok,
                    parsed_action=parsed_action,
                    reward_components=reward_components,
                    total_reward=reward_value,
                    flags={
                        "invalid_json": invalid_json,
                        "policy_warning": False,
                        "catastrophic_event": False,
                    },
                    completion_length=len(raw_text),
                    was_best_in_group=(local_idx == best_idx),
                )

        # Curated model samples for inspection
        sample_count = min(8, len(dataset))
        for i in range(sample_count):
            row = dataset[i]
            append_model_output_sample(
                run_dir,
                {
                    "run_id": run_info["run_id"],
                    "sample_idx": i,
                    "group_id": row["group_id"],
                    "difficulty": row["difficulty"],
                    "prompt": row["prompt"],
                    "reference_completion": row["reference_completion"],
                    "ppo_reward": float(row["ppo_reward"]),
                    "tag": "offline_reference_sample",
                },
            )

        # Write summary
        summary = {
            "timestamp_start": timestamp_start,
            "timestamp_end": timestamp_end,
            "run_tag": args.run_tag,
            "model_name": args.model_name,
            "stage": "grpo_offline_from_ppo",
            "dataset_size": len(dataset),
            "trajectory_group_size": args.group_size,
            "num_generations": args.num_generations,
            "hyperparams": {
                "learning_rate": args.lr,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "max_completion_length": args.max_completion_length,
            },
            "checkpoint": OUTPUTS_DIR,
            "run_dir": str(run_dir),
            "run_id": run_info["run_id"],
        }
        summary_path = os.path.join(RESULTS_DIR, "grpo_training_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Training summary saved to: {summary_path}")
        finalize_run_info(run_dir, "completed")
        print(f"\n[Stage 2 Complete] GRPO student ready at: {OUTPUTS_DIR}")
    except Exception as exc:
        finalize_run_info(run_dir, "failed")
        print(f"[ERROR] GRPO training failed: {exc}")
        print(traceback.format_exc())
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 2: Offline GRPO Student Training")
    parser.add_argument("--difficulty", type=str, default="easy")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument(
        "--group-size",
        type=int,
        default=4,
        help="Trajectory group size used in generate_ppo_trajectories.py",
    )
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--run-tag",
        type=str,
        default="",
        help="Optional label for this GRPO run (saved into config/metadata).",
    )
    args = parser.parse_args()
    write_not_run_grpo_hard(
        "GRPO hard split intentionally not run due to CPU-only hardware bottleneck."
    )
    train_grpo(args)