"""
Abstract environment interface for the AI Governance & Rollout Orchestrator.
Fully compatible with OpenEnv API constraints.
"""

from typing import Optional, Tuple, Dict, Any
from .schemas import GovernanceAction, Observation

class BaseGovernanceEnv:
    """
    Abstract OpenEnv-compatible interface for AI Governance & Rollout Orchestrator.
    """

    def reset(self, seed: Optional[int] = None, config: Optional[Dict[str, Any]] = None) -> Observation:
        """
        Reset the environment to an initial safe state.
        
        Deterministic Reset Expectations:
        - `reset(seed=s)` must predictably regenerate the same portfolio config,
          hidden state, and scenario schedule.
        
        Args:
            seed: Optional integer seed for rng.
            config: Optional dict for customizing the generated portfolio / difficulty.
            
        Returns:
            Observation: The initial simulated governance dashboard snapshot.
        """
        raise NotImplementedError

    def step(self, action: GovernanceAction) -> Tuple[Observation, float, bool, Dict[str, Any]]:
        """
        Apply a GovernanceAction and advance the environment by one step.
        
        Performance Expectations:
        - Should remain lightweight and low-latency. Avoid heavy data manipulation.
        
        Validation Behavior:
        - Action goes through schema, semantic, and policy validation tiers.
        
        Safe Early Termination:
        - Will set done=True early for catastrophic failure, or repeated invalid actions.

        Args:
            action: The GovernanceAction outputted by the agent.
            
        Returns:
            Tuple of:
            - Observation: New state snapshot.
            - Reward: Outcome-based float scalar.
            - Done: Boolean whether the episode terminated.
            - Info: Dictionary containing logging and metric data.
        """
        raise NotImplementedError

    def state(self) -> Dict[str, Any]:
        """
        Return environment metadata, scenario information, and log traces.
        
        State Exposure Limits:
        - Must NOT expose the full hidden simulator state.
        - Should only contain episode ID, step index, termination reasons, 
          and safe debugging metrics.
        """
        raise NotImplementedError
