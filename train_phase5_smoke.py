import json
import os
from typing import List, Dict

import torch
from transformers import pipeline

from ai_governance_env.env import GovernanceEnv
from ai_governance_env.policy_engine import NoOpPolicy
from ai_governance_env.prompting import build_governance_prompt, parse_action_with_fallback
from eval_baselines import evaluate_baselines

# Default model per Phase 5 Option A approval
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
# Fallback model string if memory constrained: "HuggingFaceTB/SmolLM2-135M-Instruct"

def run_smoke_test(model_name: str = DEFAULT_MODEL, num_episodes: int = 3, difficulty: str = "easy"):
    print(f"--- Loading Smoke Test Model: {model_name} [Difficulty: {difficulty}] ---")
    
    # Simple low temp generation
    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = pipeline(
        "text-generation",
        model=model_name,
        device=device,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    
    env = GovernanceEnv(difficulty=difficulty)
    no_op_policy = NoOpPolicy()
    
    overall_total_rewards = []
    total_fallbacks = 0
    
    for ep in range(num_episodes):
        obs = env.reset(seed=1000 + ep)  # separate seed cluster for model eval
        ep_reward = 0.0
        done = False
        step = 0
        
        print(f"\n[Episode {ep+1}/{num_episodes}] Started (seed={1000+ep})")
        
        while not done:
            step += 1
            
            # 1. Build prompt
            prompt = build_governance_prompt(obs)
            
            # 2. Instruct format (zero shot system prompt approximation)
            messages = [
                {"role": "system", "content": "You are a direct JSON producer. Return ONLY valid JSON."},
                {"role": "user", "content": prompt}
            ]
            
            try:
                # 3. LM pass
                out = generator(
                    messages, 
                    max_new_tokens=300,
                    do_sample=False
                )
                raw_text = out[0]["generated_text"][-1]["content"] if isinstance(out[0]["generated_text"], list) else out[0]["generated_text"]
            except Exception as e:
                # If pipeline failure, inject an empty string dictating an immediate hard fallback
                print(f"Pipeline error: {e}")
                raw_text = ""
                
            # 4. Parse & Fallback
            # Using deepcopy of observation inside parser to prevent weird mutability bounds
            action = parse_action_with_fallback(raw_text, obs, no_op_policy)
            
            # Very lightweight check for "did parse_action_with_fallback literally mirror the current config?" 
            # Note: The true heuristic check would inject a tracing flag. For now, tracking exactly if it mirrors NoOp manually.
            no_op_action = no_op_policy.decide(obs)
            used_fallback = action.model_dump() == no_op_action.model_dump()
            
            if used_fallback:
                total_fallbacks += 1
                print(f"  Step {step}: FALLBACK TRIGGERED")
            else:
                print(f"  Step {step}: Model Output Parsed Successfully.")
                
            obs = env.step(action)
            
            ep_reward += obs.reward
            done = obs.metadata.get("lifecycle_error", False) or obs.done
            
        print(f"  => Episode {ep+1} Total Context Reward: {ep_reward:.4f}")
        overall_total_rewards.append(ep_reward)
        
    avg_model_reward = sum(overall_total_rewards) / len(overall_total_rewards)
    
    print("\n--- Smoke Test Summary ---")
    print(f"Model ({model_name}) Avg Reward: {avg_model_reward:.4f}")
    print(f"Total Parser Fallbacks: {total_fallbacks}")
    
    # --- Execute baseline comparisons --- #
    baseline_rewards = evaluate_baselines(env, num_episodes=num_episodes)
    
    # Save Artifact
    os.makedirs("results", exist_ok=True)
    stats = {
        "model_name": model_name,
        "difficulty": difficulty,
        "episodes": num_episodes,
        "model_episode_rewards": overall_total_rewards,
        "model_average_reward": avg_model_reward,
        "total_fallbacks": total_fallbacks,
        "baseline_averages": baseline_rewards
    }
    
    with open(f"results/phase5_smoke_{difficulty}_results.json", "w") as f:
        json.dump(stats, f, indent=2)
        
    print("\n--- FINAL COMPARISON ---")
    print(f"Model Evaluated: {avg_model_reward:.4f}")
    for baseline_name, b_val in baseline_rewards.items():
        print(f"Baseline {baseline_name}: {b_val:.4f}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", type=str, default="easy", choices=["easy", "medium", "hard"])
    args = parser.parse_args()
    
    run_smoke_test(difficulty=args.difficulty)
