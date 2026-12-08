import json
from pathlib import Path
from typing import Dict

from ai_governance_env.env import GovernanceEnv


def evaluate_baselines(
    env: GovernanceEnv,
    num_episodes: int = 5,
    seed: int = 42,
    quiet: bool = False,
) -> Dict[str, float]:
    """Runs a multi-episodic evaluation over all baseline policies, returning average episodic rewards."""
    baselines = ["no_op", "conservative", "reactive", "balanced", "adaptive"]
    results = {b: 0.0 for b in baselines}

    if not quiet:
        print(f"\n--- Running Baseline Harness ({num_episodes} episodes, seed={seed}) ---")

    for baseline in baselines:
        total_baseline_reward = 0.0

        for ep in range(num_episodes):
            obs = env.reset(seed=seed + ep)  # deterministic seeding for exact apples-to-apples
            ep_reward = 0.0
            done = False

            while not done:
                obs = env.run_policy_step(baseline)
                ep_reward += obs.reward
                done = obs.metadata.get("lifecycle_error", False) or obs.done

            total_baseline_reward += ep_reward

        avg_reward = round(total_baseline_reward / num_episodes, 4)
        results[baseline] = avg_reward
        if not quiet:
            print(f"[{baseline}] Avg Reward: {avg_reward:.4f}")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate Stratum baseline governance policies.")
    parser.add_argument("--difficulty", type=str, default="easy", choices=["easy", "medium", "hard"])
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export", type=str, default=None, help="Optional file path to save JSON evaluation results.")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary to stdout.")
    args = parser.parse_args()

    env = GovernanceEnv(difficulty=args.difficulty)
    summary = evaluate_baselines(env, num_episodes=args.episodes, seed=args.seed, quiet=args.json)
    payload = {"difficulty": args.difficulty, "episodes": args.episodes, "seed": args.seed, "results": summary}
    if args.export:
        out_path = Path(args.export)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(payload, indent=2))
