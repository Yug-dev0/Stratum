"""
AI Governance & Rollout Orchestrator Environment

An OpenEnv-compatible RL environment for training agents to manage 
AI model portfolios under safety, policy, and business constraints.
"""

from .schemas import GovernanceAction, GovernanceObservation
from .state import EnvironmentState, GovernanceState
from .env_interface import BaseGovernanceEnv
from .env import GovernanceEnv
from .gym_wrapper import GovernanceGymEnv, OBS_FEATURE_NAMES, explain_observation
from .scenarios import SCENARIOS, ScenarioConfig, get_scenario
from .policy_engine import (
    NoOpPolicy,
    ConservativePolicy,
    ReactiveHeuristicPolicy,
    BalancedPolicy,
    AdaptivePolicy,
    make_policy,
)
from .reward_engine import RewardBreakdown, compute_reward_components
from .transition_engine import apply_action_and_step, assert_invariants

__all__ = [
    "GovernanceEnv",
    "GovernanceGymEnv",
    "GovernanceAction",
    "GovernanceObservation",
    "GovernanceState",
    "RewardBreakdown",
    "SCENARIOS",
    "ScenarioConfig",
    "get_scenario",
    "NoOpPolicy",
    "ConservativePolicy",
    "ReactiveHeuristicPolicy",
    "BalancedPolicy",
    "AdaptivePolicy",
    "make_policy",
    "OBS_FEATURE_NAMES",
    "explain_observation",
]
