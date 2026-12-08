# `ai_governance_env` — Stratum Core Environment Package

## Overview
`ai_governance_env` implements **Stratum**, an OpenEnv-compatible Reinforcement Learning and LLM post-training environment modeled as a Digital Twin of an AI rollout & governance control plane. Agents manage live model traffic, canary exposure, shadow testing, safety filter levels, and human-review escalation across competing business, safety, fairness, compliance, and cost constraints.

## Architecture & Modules

| Module | Responsibility |
|---|---|
| `env.py` | `GovernanceEnv` OpenEnv lifecycle (`reset`, `step`, `run_policy_step`, `replay_actions`, `state`, context manager) |
| `gym_wrapper.py` | `GovernanceGymEnv` (`Discrete(5)`, 30-dim `float32` observation vector, `OBS_FEATURE_NAMES`, `explain_observation`) |
| `schemas.py` | Pydantic `GovernanceAction`, `AppDecision`, `GovernanceObservation`, `.summary()`, `.risk_score()` |
| `state.py` | Internal world state dataclasses (`EnvironmentState`, `DeploymentState`, `LatentRiskState`, `ResourceState`) |
| `scenarios.py` | `EASY_SCENARIO`, `MEDIUM_SCENARIO`, `HARD_SCENARIO`, `ScenarioConfig.summary()`, `get_scenario()` |
| `validators.py` | Stage 1 schema & Stage 2 semantic validation (`ValidationResult`, grounding hints) |
| `policy_engine.py` | Compliance rules + `NoOpPolicy`, `ConservativePolicy`, `ReactiveHeuristicPolicy`, `BalancedPolicy`, `AdaptivePolicy` |
| `transition_engine.py` | Stochastic KPI/safety transitions, filter latency, human-audit mitigation, shadow capacity, regulatory state transitions |
| `reward_engine.py` | 5-pillar `RewardBreakdown` (`business`, `safety`, `fairness`, `compliance`, `cost`) + anti-gaming safeguards |
| `prompting.py` | Text observation serializer, JSON prompt builder, balanced-brace extractor, diagnostic fallback parser |
| `analyzer.py` | Reusable `.jsonl` trajectory analyzer, A–F health grading, log comparison, and CSV exporter |
| `cli.py` | Standalone CLI runner (`python -m ai_governance_env.cli --difficulty ... --policy ... --export-jsonl ...`) |
| `debug_rollout.py` | 3-strike validation & post-termination smoke verification script |

## Quick Usage
```bash
python -m ai_governance_env.cli --difficulty easy --policy all --episodes 3
```
