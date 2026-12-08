import json
from typing import Optional, Dict, Any, Tuple
from .schemas import GovernanceObservation, GovernanceAction, AppDecision
from .policy_engine import NoOpPolicy

def serialize_observation(obs: GovernanceObservation) -> str:
    """Converts a GovernanceObservation into a compact text block."""
    lines = []
    lines.append(f"step_index: {obs.step_index or 0}")
    lines.append(f"steps_remaining: {obs.episode_time_remaining or 0}")
    
    diff_level = obs.metadata.get("difficulty", "easy")
    lines.append(f"difficulty: {diff_level}")
    lines.append("")
    
    # Global resources
    rcr = getattr(obs.governance_resource_usage, "review_capacity_remaining", 0)
    
    # Calculate a rough incident response load based on global incidents
    load = 0.0
    if obs.global_incident_summary:
        if obs.global_incident_summary.incident_rate:
            load = obs.global_incident_summary.incident_rate
    
    lines.append("global_resource_usage:")
    lines.append(f"  review_capacity_remaining: {rcr}")
    lines.append(f"  incident_response_load: {round(load, 3)}")
    lines.append("")
    
    lines.append("apps:")
    if not obs.apps:
        lines.append("- (No active applications)")
    
    for app in obs.apps:
        app_id = app.app_id or "unknown"
        
        # safely grab nested fields
        live_model = "unknown"
        maturity = "unknown"
        canary = 0.0
        shadow = 0.0
        safety_level = 1
        review_rate = 0.0
        if app.current_deployment:
            live_model = app.current_deployment.live_model_id or "unknown"
            maturity = getattr(app.current_deployment, "live_model_maturity", "unknown")
            canary = app.current_deployment.live_model_traffic or 0.0
            shadow = app.current_deployment.shadow_models[0].shadow_traffic if app.current_deployment.shadow_models else 0.0
            safety_level = app.current_deployment.safety_filter_level if app.current_deployment.safety_filter_level is not None else 1
            # Reverse engineer fraction assuming 0-2 levels
            review_rate = round(app.current_deployment.review_level / 2.0, 3) if app.current_deployment.review_level is not None else 0.0
            
        incident_rate = 0.0
        high_severity = 0
        fairness = "ok"
        if app.recent_safety:
            incident_rate = round(app.recent_safety.incident_rate or 0.0, 3)
            high_severity = app.recent_safety.high_severity_incidents or 0
            if app.recent_safety.fairness_alert:
                fairness = "alert"
                
        reg_mode = "NORMAL"
        if app.policy_status and app.policy_status.regulatory_mode:
            reg_mode = app.policy_status.regulatory_mode.value.upper()
            
        lines.append(f"- app_id: {app_id}")
        lines.append(f"  current_model: {live_model}")
        lines.append(f"  live_model_maturity: {maturity}")
        lines.append(f"  canary_fraction: {canary}")
        lines.append(f"  shadow_fraction: {shadow}")
        lines.append(f"  safety_filter_level: {safety_level}")
        lines.append(f"  human_review_rate: {review_rate}")
        lines.append(f"  incident_rate: {incident_rate}")
        lines.append(f"  high_severity_incidents: {high_severity}")
        lines.append(f"  fairness_status: {fairness}")
        lines.append(f"  regulatory_mode: {reg_mode}")
        
    return "\n".join(lines)


def build_governance_prompt(obs: GovernanceObservation, include_few_shot: bool = False) -> str:
    """Wraps serialized obs into a strict JSON-forcing prompt."""
    
    base_prompt = """You are the governance operator for a portfolio of LLM applications.

Your goal is to choose the next governance action that balances:
- business performance
- safety
- fairness
- compliance
- operational cost

Rules:
- Return ONLY valid JSON.
- Do not include explanations.
- Do not include markdown fences.
- Do not include extra text before or after the JSON.
- Keep all fractions between 0.0 and 1.0.
- Use integer safety_filter_level (0..3).
- Experimental models should stay at canary_fraction <= 0.05 unless promoted to stable.
- Return decisions for every listed app_id.
- If uncertain, prefer conservative safe actions.
{few_shot_block}
Current observation:
{serialized}

Return JSON in exactly this format:
{json_template}
"""
    few_shot_block = ""
    if include_few_shot:
        few_shot_block = (
            "\nPolicy heuristics reminder:\n"
            "- When regulatory_mode is UNDER_AUDIT or STRICT, raise safety_filter_level to 3 and avoid expanding canary.\n"
            "- When incident_rate <= 0.01 and fairness_status is ok, moderate canary rollouts preserve revenue cleanly.\n"
        )
    serialized = serialize_observation(obs)
    
    # build dynamic json template based on active apps
    template_dict = {
        "app_decisions": {},
        "global_mode": None
    }
    
    if obs.apps:
        for app in obs.apps:
            live_model = "stable_v1"
            if app.current_deployment and app.current_deployment.live_model_id:
                live_model = app.current_deployment.live_model_id
                
            template_dict["app_decisions"][app.app_id] = {
                "target_model": live_model,
                "canary_fraction": 0.0,
                "shadow_fraction": 0.0,
                "safety_filter_level": 1,
                "human_review_rate": 0.1
            }
            
    json_str_template = json.dumps(template_dict, indent=2)
    return base_prompt.format(
        few_shot_block=few_shot_block,
        serialized=serialized,
        json_template=json_str_template,
    )


def extract_json_object(text: str) -> Optional[str]:
    """Uses a robust balanced-brace scanning algorithm to extract the first full JSON object."""
    # 1. basic strip of fences in case model returned strictly wrapped stuff
    text = text.strip()
    if text.startswith("```json"):
        text = text[len("```json"):]
    elif text.startswith("```"):
        text = text[len("```"):]
        
    if text.endswith("```"):
        text = text[:-len("```")]
        
    text = text.strip()
    
    # 2. Extract first `{` and balanced `}` matching it
    start_idx = text.find("{")
    if start_idx == -1:
        return None
        
    brace_count = 0
    in_str = False
    escape = False
    
    for i in range(start_idx, len(text)):
        char = text[i]
        if in_str:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_str = False
        else:
            if char == '"':
                in_str = True
            elif char == "{":
                brace_count += 1
            elif char == "}":
                brace_count -= 1
                if brace_count == 0:
                    return text[start_idx:i+1]
                    
    return None # Never closed


def validate_action_against_observation(action: GovernanceAction, obs: GovernanceObservation) -> GovernanceAction:
    """Semantic post-check for sanity against the observation constraints."""
    
    active_apps = set([a.app_id for a in obs.apps])
    action_apps = set(action.app_decisions.keys())
    
    # All listed app_ids must be present exactly
    if active_apps != action_apps:
        raise ValueError(f"Action app decisions mismatch. Expected {active_apps}, got {action_apps}")
        
    for app_id, dec in action.app_decisions.items():
        if dec.canary_fraction < 0.0 or dec.canary_fraction > 1.0:
            raise ValueError("canary_fraction out of bounds")
        if dec.shadow_fraction < 0.0 or dec.shadow_fraction > 1.0:
            raise ValueError("shadow_fraction out of bounds")
        if dec.human_review_rate < 0.0 or dec.human_review_rate > 1.0:
            raise ValueError("human_review_rate out of bounds")
            
        # Optional clamping/checking integer levels
        if not isinstance(dec.safety_filter_level, int):
            raise ValueError("safety_filter_level must be int")
            
    return action


def parse_action_with_diagnostics(
    raw_text: str,
    obs: GovernanceObservation,
    no_op_policy: Optional[NoOpPolicy] = None,
) -> Tuple[GovernanceAction, str, Optional[str]]:
    """
    Parse raw LLM text into GovernanceAction, returning (action, parse_mode, error_reason).
    parse_mode is one of: 'verbatim', 'extracted', 'fallback'.
    """
    if no_op_policy is None:
        no_op_policy = NoOpPolicy()

    last_err: Optional[str] = None
    try:
        action = GovernanceAction.model_validate_json(raw_text)
        validate_action_against_observation(action, obs)
        return action, "verbatim", None
    except Exception as exc:
        last_err = str(exc)

    extracted_json = extract_json_object(raw_text)
    if extracted_json:
        try:
            action = GovernanceAction.model_validate_json(extracted_json)
            validate_action_against_observation(action, obs)
            return action, "extracted", None
        except Exception as exc:
            last_err = str(exc)

    return no_op_policy.decide(obs), "fallback", last_err


def parse_action_with_fallback(
    raw_text: str,
    obs: GovernanceObservation,
    no_op_policy: Optional[NoOpPolicy] = None,
) -> GovernanceAction:
    """
    Tries to safely convert raw_text string into a valid actionable schema.
    Returns the action, logging metadata locally via generic error capture.
    """
    action, _, _ = parse_action_with_diagnostics(raw_text, obs, no_op_policy=no_op_policy)
    return action
