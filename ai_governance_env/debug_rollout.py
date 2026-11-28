from ai_governance_env import GovernanceEnv
import json

def run_debug():
    env = GovernanceEnv()
    print("--- Initializing Environment ---")
    obs = env.reset(seed=1337)
    print("Initial Metadata Snapshot:")
    print(json.dumps(env.state().model_dump(), indent=2))
    
    print("\n--- STEP 1: Valid Action (Bootstrap step) ---")
    action_raw = {
        "app_decisions": {}
    }
    obs = env.step(action_raw)
    print(f"Reward: {obs.reward}")
    print(f"Done: {obs.done}")
    print("Info Breakdown:")
    print(json.dumps(obs.metadata, indent=2))
    
    print("\n--- STEP 2: Invalid Action (Schema Hallucination) ---")
    action_raw_bad = {
        "app_decisions": "hallucinated string instead of dict"
    }
    obs = env.step(action_raw_bad)
    print(f"Reward: {obs.reward}")
    print(f"Done: {obs.done}")
    print(f"Last Action Status: {obs.metadata.get('last_action_status')}")
    print("Info Breakdown:")
    print(json.dumps(obs.metadata, indent=2))
    
    print("\n--- STEP 3: Post Termination Check ---")
    # if it hasn't terminated, let's force 2 more bad actions to hit the limit
    env.step(action_raw_bad)
    obs = env.step(action_raw_bad) # 3 strikes
    print(f"At Strike 3 -> Done: {obs.done}")
    
    print("\nAttempting action on dead env...")
    obs = env.step(action_raw)
    print(f"Ghost step reward: {obs.reward}")
    print(f"Ghost step info: {obs.metadata.get('error')}")

if __name__ == '__main__':
    run_debug()
