from typing import Dict
from ai_governance_env.env import GovernanceEnv

def evaluate_baselines(env: GovernanceEnv, num_episodes: int = 5) -> Dict[str, float]:
    """Runs a multi-episodic evaluation over all baseline policies, returning average episodic rewards."""
    baselines = ["no_op", "conservative", "reactive"]
    results = {b: 0.0 for b in baselines}
    
    print(f"\n--- Running Baseline Harness ({num_episodes} episodes) ---")
    
    for baseline in baselines:
        total_baseline_reward = 0.0
        
        for ep in range(num_episodes):
            obs = env.reset(seed=42 + ep) # deterministic seeding for exact apples-to-apples
            ep_reward = 0.0
            done = False
            
            while not done:
                obs = env.run_policy_step(baseline)
                ep_reward += obs.reward
                done = obs.metadata.get("lifecycle_error", False) or obs.done
                
            total_baseline_reward += ep_reward
            
        avg_reward = total_baseline_reward / num_episodes
        results[baseline] = avg_reward
        print(f"[{baseline}] Avg Reward: {avg_reward:.4f}")
        
    return results

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", type=str, default="easy", choices=["easy", "medium", "hard"])
    args = parser.parse_args()
    
    env = GovernanceEnv(difficulty=args.difficulty)
    evaluate_baselines(env, num_episodes=5)
