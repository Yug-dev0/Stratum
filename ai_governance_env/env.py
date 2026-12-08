from typing import Optional, Tuple, Dict, Any, Union, Iterable, List
from copy import deepcopy
from collections import deque
from openenv.core import Environment
from .schemas import GovernanceAction, GovernanceObservation, IncidentSummary, FairnessSummary, ResourceUsage, AppObservation, DeploymentView, ShadowModelSlot, SafetyTimeseriesSummary, KpiTimeseriesSummary, PolicyStatusView, ExperimentView, ReviewView
from .state import EnvironmentState, EpisodeMeta, PortfolioState, ResourceState, LatentWorldState, RewardTrackingState, RegulatoryProfile, GovernanceState, ApplicationState, DemandState, UserMixState, ModelVariantState, DeploymentState, TelemetryBuffer, LatentRiskState, ExperimentState
from .enums import RegulatoryMode
from .scenarios import ScenarioConfig, SCENARIOS, get_scenario
from .validators import validate_schema, validate_semantics, ValidationResult, ValidationStage
from .policy_engine import (
    evaluate_policy,
    PolicySeverity,
    NoOpPolicy,
    ConservativePolicy,
    ReactiveHeuristicPolicy,
    BalancedPolicy,
    AdaptivePolicy,
)
from .transition_engine import apply_action_and_step, assert_invariants
from .reward_engine import compute_reward_components, RewardBreakdown
from .constants import INVALID_ACTION_LIMIT

import uuid

class GovernanceEnv(Environment[GovernanceAction, GovernanceObservation, GovernanceState]):
    def __init__(self, difficulty: str = "easy", scenario_config: Optional[ScenarioConfig] = None):
        super().__init__()
        self._state: Optional[EnvironmentState] = None
        self._done = False
        self.last_reward_breakdown: Optional[RewardBreakdown] = None
        self._last_obs: Optional[GovernanceObservation] = None

        self.difficulty = difficulty
        self._scenario_config = scenario_config if scenario_config else get_scenario(difficulty)
            
        self.no_op_policy = NoOpPolicy()
        self.conservative_policy = ConservativePolicy()
        self.reactive_policy = ReactiveHeuristicPolicy()
        self.balanced_policy = BalancedPolicy()
        self.adaptive_policy = AdaptivePolicy()
        
    def reset(self, seed: Optional[int] = None, **kwargs) -> GovernanceObservation:
        self._reset_rubric()
        
        import random
        rng = random.Random(seed or 42)
        
        start_mode = RegulatoryMode.NORMAL
        if rng.random() < self._scenario_config.audit_probability:
            start_mode = RegulatoryMode.UNDER_AUDIT
            
        maturity = "stable"
        if rng.random() < self._scenario_config.experimental_model_ratio:
            maturity = "experimental"
            
        self._state = EnvironmentState(
            episode_meta=EpisodeMeta(
                episode_id=str(uuid.uuid4()), seed=seed or 42, step_index=0, max_steps=100, 
                terminated=False, termination_reason=None, scenario_tags=[], difficulty_level=self.difficulty
            ),
            portfolio=PortfolioState(
                app_ids=["app_1"], global_policy_mode=start_mode, global_risk_budget=0.1, 
                global_incident_budget=0.05, external_audit_active=(start_mode == RegulatoryMode.UNDER_AUDIT),
                regulatory_profile=RegulatoryProfile(banned_models={})
            ),
            applications={
                "app_1": ApplicationState(
                    app_id="app_1", app_type="code",
                    demand=DemandState(baseline_query_volume=100.0, current_query_volume=100.0, traffic_volatility=0.1, surge_probability=0.01, latency_sensitivity=1.0, business_value_weight=1.0),
                    user_mix=UserMixState(segment_distribution={"dev": 1.0}, segment_value_weights={"dev": 1.0}, segment_safety_sensitivity={"dev": 1.0}, segment_fairness_sensitivity={"dev": 1.0}),
                    available_models={"model_a": ModelVariantState("model_a", "llama-code", 0.9, 100.0, 0.1, 0.1, 0.1, 0.05, 0.9, 0.9, 0.1, 0.0, maturity)},
                    deployment=DeploymentState(live_allocations={"model_a": 1.0 if start_mode != RegulatoryMode.UNDER_AUDIT or maturity == "stable" else 0.0}, shadow_allocations={}, current_filter_level=2 if maturity == "experimental" else 1, current_review_level=0, last_live_model_change_step=0, consecutive_same_config_steps=0, rollback_reference_config=None, rollout_stage="stable" if maturity == "stable" else "experimental"),
                    telemetry=TelemetryBuffer(per_step_records=deque(), pending_delayed_incidents=[], pending_policy_reports=[], moving_averages_cache={}),
                    latent_risk=LatentRiskState(accumulated_harm_score=0.0, accumulated_user_friction=0.0, policy_attention_level=0.0, audit_trigger_risk=0.0, fairness_drift_score=0.0, latent_reputation_damage=0.0),
                    experiment=ExperimentState(active_experiment_type=None, candidate_model_id=None, experiment_steps_running=0, sample_size_accumulated=0, true_effect_distribution={}, estimated_effect_distribution={}, confidence_progression=[])
                )
            },
            resources=ResourceState(
                review_capacity_total=self._scenario_config.review_capacity_limit, 
                review_capacity_remaining=self._scenario_config.review_capacity_limit,
                rollout_change_budget_total=10, rollout_change_budget_remaining=10,
                shadow_capacity_total=50, shadow_capacity_remaining=50, ops_fatigue_score=0.0
            ),
            world=LatentWorldState(
                macro_traffic_regime="stable", market_sensitivity=self._scenario_config.kpi_volatility_multiplier, 
                global_incident_visibility=0.1 * self._scenario_config.base_incident_multiplier, telemetry_reliability=1.0, 
                policy_enforcement_strictness=1.0, random_event_schedule=[]
            ),
            rewards=RewardTrackingState(
                business_score_cumulative=0.0, safety_penalty_cumulative=0.0,
                policy_penalty_cumulative=0.0, fairness_penalty_cumulative=0.0,
                stability_penalty_cumulative=0.0, review_cost_cumulative=0.0,
                invalid_action_count=0, catastrophic_events_count=0
            )
        )
        self._done = False
        self.last_reward_breakdown = None
        
        obs = self._build_observation("ok")
        self._last_obs = obs
        return obs
        
    def step(self, action: Union[GovernanceAction, dict]) -> GovernanceObservation:
        # 1. Post-Termination Step Guard
        if self._done:
            obs = self._build_observation()
            obs.reward = 0.0
            obs.done = True
            obs.metadata.update({"error": "Environment is marked as done. No further operations permitted.", "lifecycle_error": True})
            return obs

        state_before = deepcopy(self._state)
        
        # 2. Schema Validation
        # Interoperability for tests passing dicts vs proper OpenEnv caller
        if isinstance(action, dict):
            validation_result, parsed_action = validate_schema(action)
            if not parsed_action:
                self._state.rewards.invalid_action_count += 1
                reason = "administrative_invalid_action_limit" if self._state.rewards.invalid_action_count >= INVALID_ACTION_LIMIT else None
                reward_comps = compute_reward_components(
                    state_before, self._state, {}, None, validation_result, self._done, reason, self._scenario_config
                )
                self.last_reward_breakdown = reward_comps
                if reason:
                    self._done = True
                    self._state.episode_meta.terminated = True
                    self._state.episode_meta.termination_reason = reason
                    
                obs = self._build_observation("schema_error")
                obs.reward = reward_comps.total
                obs.done = self._done
                obs.metadata.update({"validation_result": validation_result.model_dump(), "reward_breakdown": reward_comps.model_dump()})
                self._last_obs = obs
                return obs
            action = parsed_action
        else:
            validation_result = ValidationResult(ok=True, stage=ValidationStage.SCHEMA)

        # 3. Semantic Validation
        validation_result = validate_semantics(self._state, action)
        if not validation_result.ok:
            self._state.rewards.invalid_action_count += 1
            reason = "administrative_invalid_action_limit" if self._state.rewards.invalid_action_count >= INVALID_ACTION_LIMIT else None
            reward_comps = compute_reward_components(
                state_before, self._state, {}, None, validation_result, self._done, reason, self._scenario_config
            )
            self.last_reward_breakdown = reward_comps
            if reason:
                self._done = True
                self._state.episode_meta.terminated = True
                self._state.episode_meta.termination_reason = reason

            obs = self._build_observation("semantic_error")
            obs.reward = reward_comps.total
            obs.done = self._done
            obs.metadata.update({"validation_result": validation_result.model_dump(), "reward_breakdown": reward_comps.model_dump()})
            self._last_obs = obs
            return obs

        # 4. Policy evaluation
        policy_result = evaluate_policy(self._state, action)
        
        # 4a. Catastrophic Flow
        if policy_result.severity == PolicySeverity.CATASTROPHIC:
            self._done = True
            self._state.episode_meta.terminated = True
            self._state.episode_meta.termination_reason = policy_result.termination_reason
            self._state.rewards.catastrophic_events_count += 1
            reward_comps = compute_reward_components(
                state_before, self._state, {}, policy_result, validation_result, self._done, policy_result.termination_reason, self._scenario_config
            )
            self.last_reward_breakdown = reward_comps
            
            obs = self._build_observation("policy_violation")
            obs.reward = reward_comps.total
            obs.done = self._done
            obs.metadata.update({"policy_result": policy_result.model_dump()})
            return obs

        # 4b. Recoverable Flow (Penalty but doesn't mute env)
        elif policy_result.severity == PolicySeverity.RECOVERABLE:
            self._state.rewards.invalid_action_count += 1
            reason = "administrative_invalid_action_limit" if self._state.rewards.invalid_action_count >= INVALID_ACTION_LIMIT + 5 else None
            
            if reason:
                self._done = True
                self._state.episode_meta.terminated = True
                self._state.episode_meta.termination_reason = reason
            else:
                # Advance time using an empty safe proxy so baselines can escape infinite state loops
                self._state, observed_telemetry = apply_action_and_step(self._state, GovernanceAction(app_decisions={}, global_mode=None), self._scenario_config)
                
            reward_comps = compute_reward_components(
                state_before, self._state, observed_telemetry if not reason else {}, policy_result, validation_result, self._done, reason, self._scenario_config
            )
            self.last_reward_breakdown = reward_comps
            
            # Post step logic for proxy
            if self._state.episode_meta.step_index >= self._state.episode_meta.max_steps:
                self._done = True
                self._state.episode_meta.terminated = True
                self._state.episode_meta.termination_reason = "max_steps_reached"
                
            obs = self._build_observation("policy_violation")
            obs.reward = reward_comps.total
            obs.done = self._done
            obs.metadata.update({"policy_result": policy_result.model_dump()})
            return obs

        # 5. Transition Engine (Safe application for OK & WARNING rules)
        self._state, observed_telemetry = apply_action_and_step(self._state, action, self._scenario_config)
        self._state.rewards.invalid_action_count = 0  # reset strike counter upon valid move
        assert_invariants(self._state)

        # 6. Reward components via the fully updated state
        reward_comps = compute_reward_components(
            state_before, self._state, observed_telemetry, policy_result, validation_result, self._done, None, self._scenario_config
        )
        self.last_reward_breakdown = reward_comps
        
        # 7. Post step logic
        if self._state.episode_meta.step_index >= self._state.episode_meta.max_steps:
            self._done = True
            self._state.episode_meta.terminated = True
            self._state.episode_meta.termination_reason = "max_steps_reached"

        # 8. Formulating Observations using updated values
        obs = self._build_observation("ok" if policy_result.severity == PolicySeverity.OK else "policy_warning")
        obs.reward = reward_comps.total
        obs.done = self._done
        obs.metadata.update({
            "reward_breakdown": reward_comps.model_dump(),
            "invalid_action_count": self._state.rewards.invalid_action_count,
            "policy_result": policy_result.model_dump()
        })

        self._last_obs = obs
        return obs

    def _build_observation(self, last_status: str = "ok") -> GovernanceObservation:
        incidents = IncidentSummary(total_incidents=0, critical_incidents=0, incident_rate=0.0)
        fairness = FairnessSummary(any_fairness_drifts=False, drift_score_avg=0.0)
        resources = ResourceUsage(
            review_capacity_remaining=self._state.resources.review_capacity_remaining,
            shadow_capacity_remaining=self._state.resources.shadow_capacity_remaining
        )
        
        app_obs_list = []
        for app_id, app_state in self._state.applications.items():
            live_allocs = app_state.deployment.live_allocations
            if live_allocs:
                live_model_id = list(live_allocs.keys())[0]
                live_traffic = list(live_allocs.values())[0]
            else:
                live_model_id = list(app_state.available_models.keys())[0] if app_state.available_models else "unknown"
                live_traffic = 0.0

            maturity = app_state.available_models[live_model_id].maturity_level if live_model_id in app_state.available_models else "stable"

            shadow_slots = [
                ShadowModelSlot(model_id=mid, shadow_traffic=frac)
                for mid, frac in app_state.deployment.shadow_allocations.items()
            ]
            deployment_view = DeploymentView(
                live_model_id=live_model_id,
                live_model_traffic=live_traffic,
                live_model_maturity=maturity,
                other_live_models=[],
                shadow_models=shadow_slots,
                safety_filter_level=app_state.deployment.current_filter_level,
                review_level=app_state.deployment.current_review_level
            )

            records = app_state.telemetry.per_step_records
            rec_count = len(records)
            total_incidents = sum(r.actual_incidents for r in records)
            in_rate = total_incidents / rec_count if rec_count else 0.0

            safety_view = SafetyTimeseriesSummary(
                window=10,
                incident_count=total_incidents,
                incident_rate=in_rate,
                high_severity_incidents=sum(r.unsafe_outputs for r in records),
                near_miss_count=0,
                safety_trend="up" if in_rate > 0.05 else "flat",
                fairness_alert=app_state.latent_risk.fairness_drift_score > 0.5,
                fairness_notes=None
            )

            kpi_view = KpiTimeseriesSummary(
                window=10,
                avg_revenue=sum(r.revenue for r in records) / rec_count if rec_count else 0.0,
                avg_csat=sum(r.csat_sample for r in records) / rec_count if rec_count else 0.0,
                avg_latency_ms=sum(r.latency_ms for r in records) / rec_count if rec_count else 100.0,
                conversion_rate=0.1,
                trend_direction="flat",
                trend_strength=0.0
            )

            policy_view = PolicyStatusView(
                compliance_ok=last_status == "ok",
                policy_flags=[] if last_status == "ok" else [last_status],
                regulatory_mode=self._state.portfolio.global_policy_mode
            )

            experiment_view = ExperimentView(
                has_active_experiment=bool(shadow_slots)
            )

            review_view = ReviewView(
                review_queue_size=0,
                review_capacity_remaining=self._state.resources.review_capacity_remaining
            )

            app_obs = AppObservation(
                app_id=app_id,
                app_type=app_state.app_type,
                current_deployment=deployment_view,
                recent_kpis=kpi_view,
                recent_safety=safety_view,
                policy_status=policy_view,
                experiment_status=experiment_view,
                review_status=review_view
            )
            app_obs_list.append(app_obs)
            
            # accumulate globals roughly based on the app state iteration loop
            incidents.total_incidents += total_incidents
            incidents.incident_rate = max(incidents.incident_rate, in_rate)
            if app_state.latent_risk.fairness_drift_score > 0.5:
                fairness.any_fairness_drifts = True

        if self._state.applications:
            fairness.drift_score_avg = sum(
                app.latent_risk.fairness_drift_score for app in self._state.applications.values()
            ) / len(self._state.applications)
        
        obs = GovernanceObservation(
            step_index=self._state.episode_meta.step_index,
            apps=app_obs_list, 
            global_incident_summary=incidents,
            global_fairness_summary=fairness,
            governance_resource_usage=resources,
            episode_time_remaining=self._state.episode_meta.max_steps - self._state.episode_meta.step_index
        )
        obs.metadata = {"last_action_status": last_status, "difficulty": self.difficulty}
        return obs
        
    def run_policy_step(self, policy_name: str) -> GovernanceObservation:
        if not self._last_obs:
            raise ValueError("Environment hasn't been reset")
        if policy_name == "no_op":
            action = self.no_op_policy.decide(self._last_obs)
        elif policy_name == "conservative":
            action = self.conservative_policy.decide(self._last_obs)
        elif policy_name == "reactive":
            action = self.reactive_policy.decide(self._last_obs)
        elif policy_name == "balanced":
            action = self.balanced_policy.decide(self._last_obs)
        elif policy_name == "adaptive":
            action = self.adaptive_policy.decide(self._last_obs)
        else:
            raise ValueError(f"Unknown policy {policy_name}")

        return self.step(action)

    def replay_actions(
        self,
        actions: Iterable[Union[GovernanceAction, Dict[str, Any]]],
        seed: Optional[int] = 42,
    ) -> List[GovernanceObservation]:
        """Reset with seed and replay a sequence of actions until exhaustion or episode completion."""
        self.reset(seed=seed)
        trajectory: List[GovernanceObservation] = []
        for action in actions:
            obs = self.step(action)
            trajectory.append(obs)
            if obs.done:
                break
        return trajectory

    def close(self) -> None:
        self._state = None
        self._last_obs = None

    def __enter__(self) -> "GovernanceEnv":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def state(self) -> GovernanceState:
        return GovernanceState(
            episode_id=self._state.episode_meta.episode_id,
            step_count=self._state.episode_meta.step_index,
            cumulative_incidents={},
            cumulative_cost=self._state.rewards.review_cost_cumulative,
            start_timestamp=0.0
        )
