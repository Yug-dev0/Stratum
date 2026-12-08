import argparse
import json

from ai_governance_env import GovernanceEnv


def run_debug(difficulty: str = "easy", seed: int = 1337):
    env = GovernanceEnv(difficulty=difficulty)
    print(f"--- Initializing Stratum Environment (difficulty={difficulty}, seed={seed}) ---")
    obs = env.reset(seed=seed)
    print("Initial Summary Snapshot:")
    print(json.dumps(obs.to_compact_dict(), indent=2))
    print("Initial Metadata Snapshot:")
    print(json.dumps(env.state().model_dump(), indent=2))

    print("\n--- STEP 1: Valid Action (Bootstrap step) ---")
    action_raw = {"app_decisions": {}}
    obs = env.step(action_raw)
    print(f"Reward: {obs.reward} | Risk: {obs.risk_score()}")
    print(f"Done: {obs.done}")
    print("Info Breakdown:")
    print(json.dumps(obs.metadata, indent=2))

    print("\n--- STEP 2: Invalid Action (Schema Hallucination) ---")
    action_raw_bad = {"app_decisions": "hallucinated string instead of dict"}
    obs = env.step(action_raw_bad)
    print(f"Reward: {obs.reward}")
    print(f"Done: {obs.done}")
    print(f"Last Action Status: {obs.metadata.get('last_action_status')}")
    print("Info Breakdown:")
    print(json.dumps(obs.metadata, indent=2))

    print("\n--- STEP 3: Post Termination Check ---")
    env.step(action_raw_bad)
    obs = env.step(action_raw_bad)  # 3 strikes
    print(f"At Strike 3 -> Done: {obs.done}")

    print("\nAttempting action on dead env...")
    obs = env.step(action_raw)
    print(f"Ghost step reward: {obs.reward}")
    print(f"Ghost step info: {obs.metadata.get('error')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Stratum debug rollout smoke check.")
    parser.add_argument("--difficulty", default="easy", choices=["easy", "medium", "hard"])
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    run_debug(difficulty=args.difficulty, seed=args.seed)
