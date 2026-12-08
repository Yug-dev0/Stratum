"""Command-line runner for Stratum governance episodes and baseline comparisons."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .env import GovernanceEnv

SUPPORTED_POLICIES = ["no_op", "conservative", "reactive", "balanced", "adaptive"]


def run_episodes(
    difficulty: str = "easy",
    policies: Optional[List[str]] = None,
    episodes: int = 3,
    seed: int = 42,
    max_steps: int = 100,
    export_jsonl: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """Run deterministic evaluation episodes across selected policies and return summary stats."""
    selected = policies or SUPPORTED_POLICIES
    env = GovernanceEnv(difficulty=difficulty)
    summary: Dict[str, Dict[str, float]] = {}
    trace_rows: List[str] = []

    for policy in selected:
        ep_rewards: List[float] = []
        ep_steps: List[int] = []
        for ep in range(episodes):
            ep_seed = seed + ep
            env.reset(seed=ep_seed)
            total_reward = 0.0
            done = False
            steps = 0
            while not done and steps < max_steps:
                obs = env.run_policy_step(policy)
                step_reward = float(obs.reward or 0.0)
                total_reward += step_reward
                steps = int(obs.step_index)
                done = bool(obs.done or obs.metadata.get("lifecycle_error", False))
                if export_jsonl is not None:
                    app = obs.apps[0] if obs.apps else None
                    rb = env.last_reward_breakdown.as_dict() if env.last_reward_breakdown else {}
                    row: Dict[str, Any] = {
                        "algo": policy,
                        "difficulty": difficulty,
                        "seed": ep_seed,
                        "episode": ep + 1,
                        "step": steps,
                        "obs": obs.summary(),
                        "action": {"action_name": policy},
                        "reward": rb or {"total": round(step_reward, 4)},
                        "flags": {
                            "invalid": False,
                            "warning": not (app.policy_status.compliance_ok if app else True),
                            "catastrophic": bool(obs.metadata.get("termination_reason")),
                            "done": done,
                        },
                        "termination_reason": obs.metadata.get("termination_reason"),
                    }
                    trace_rows.append(json.dumps(row))
            ep_rewards.append(total_reward)
            ep_steps.append(steps)

        summary[policy] = {
            "mean_reward": round(sum(ep_rewards) / len(ep_rewards), 4),
            "min_reward": round(min(ep_rewards), 4),
            "max_reward": round(max(ep_rewards), 4),
            "mean_steps": round(sum(ep_steps) / len(ep_steps), 2),
        }

    if export_jsonl is not None:
        out_path = Path(export_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(trace_rows) + ("\n" if trace_rows else ""), encoding="utf-8")

    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Stratum AI Governance CLI runner")
    parser.add_argument("--difficulty", default="easy", choices=["easy", "medium", "hard"])
    parser.add_argument("--policy", default="all", choices=["all", *SUPPORTED_POLICIES])
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=100, help="Max steps per episode (1..100)")
    parser.add_argument("--export-jsonl", type=str, default=None, help="Optional output path for .jsonl trace")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output")
    args = parser.parse_args(argv)

    policies = SUPPORTED_POLICIES if args.policy == "all" else [args.policy]
    results = run_episodes(
        difficulty=args.difficulty,
        policies=policies,
        episodes=max(1, args.episodes),
        seed=args.seed,
        max_steps=max(1, min(100, args.steps)),
        export_jsonl=args.export_jsonl,
    )

    if args.as_json:
        print(json.dumps({"difficulty": args.difficulty, "episodes": args.episodes, "results": results}, indent=2))
    else:
        print(f"Stratum CLI Evaluation | difficulty={args.difficulty} | episodes={args.episodes}")
        for name, stats in results.items():
            print(
                f"  {name:<13} mean={stats['mean_reward']:>8.3f} "
                f"(min={stats['min_reward']:>7.3f}, max={stats['max_reward']:>7.3f}, steps={stats['mean_steps']})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
