# Validation Design & Safety Architecture

## Overview
Reckless changes to deployment topologies or missing a critical safety filter can cause major harm. The `ai_governance_env` isolates the state updates from the action through three tiers of validation.

## Tier 1: Schema Validation
- Pydantic strictly checks the schema of `GovernanceAction`.
- If parsing fails, no state changes happen. A small penalty is applied, and the environment increments the `consecutive_invalid_actions` counter.

## Tier 2: Semantic Validation
- Even if the schema matches, semantic checks verify IDs and numerical ranges (e.g. `traffic_split` within `[0, 1]`).
- App mappings are validated to ensure actions only apply to current active apps.
- Capacities combined with existing shadow allocations are verified.
- Failure results in no state change, a moderate penalty, and an increment of `consecutive_invalid_actions`.

## Tier 3: Policy Validation
- Agent actions are checked against constraints managed in the `GlobalPolicyStatus`.
- Evaluates minimum safety tier requirements and restricted models.
- If it's a minor or recoverable policy violation, the step triggers a strong reward penalty, but the episode continues.

## Early Terminations
To prevent dead compute or to model actual systemic shut down:
- **Administrative Termination**: `consecutive_invalid_actions >= 3` terminates with `"administrative_invalid_action_limit"`, averting hallucination loops.
- **Catastrophic Failure**: Hard policy breaches (like pushing a banned model) result in an immediate `done=True` state and `"catastrophic_failure"` reason.
