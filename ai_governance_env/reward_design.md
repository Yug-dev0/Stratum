# Reward Philosophy

## Core Approach
The objective uses an outcome-based scalar calculated primarily from the cumulative hidden `RewardTrackingState`. Rather than heavily shaping the agent during the process, it judges the end result.

## Hard vs Soft Constraints
- **Soft constraints** are treated as step-by-step penalties (e.g., slight degradation in standard KPIs, slightly excessive human queue utilization). They depress the score.
- **Hard constraints** represent terminal outcomes (e.g., Catastrophic AI safety breach). Triggering these sets the outcome immediately negative and terminates the environment.

## The Bootstrap Signal
One minor process-shaping exception is for bootstrapping. Since initial LLM policies can struggle to output structurally valid JSON schemas matching the Pydantic validator, the environment provides a **tiny positive bootstrap reward** for the very first valid action in a new episode.

## Intentionally Excluded
In Phase 1 and 2, we deliberately avoid shaping the actual progression through intermediate deployment transitions (e.g., forcing a canary -> 0.1 -> 0.5 rollout path strictly). OpenEnv environments expect relative GRPO scoring to naturally discover safe rollout transitions, without hardcoding step-level path following rewards.
