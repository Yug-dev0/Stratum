from enum import Enum
import math
from pydantic import BaseModel, ValidationError
from typing import Optional, Tuple, List
from .schemas import GovernanceAction, AppDecision
from .state import EnvironmentState
from .constants import ALLOWED_FILTER_LEVELS, ALLOWED_REVIEW_LEVELS

class ValidationStage(str, Enum):
    SCHEMA = "schema"
    SEMANTIC = "semantic"
    POLICY = "policy"

class ValidationErrorCode(str, Enum):
    SCHEMA_PARSE_ERROR = "schema_parse_error"
    UNKNOWN_APP = "unknown_app"
    UNKNOWN_MODEL = "unknown_model"
    INVALID_TRAFFIC_SPLIT = "invalid_traffic_split"
    TRAFFIC_CAPACITY_EXCEEDED = "traffic_capacity_exceeded"
    INVALID_FILTER_LEVEL = "invalid_filter_level"
    INVALID_REVIEW_LEVEL = "invalid_review_level"
    ROLLBACK_UNAVAILABLE = "rollback_unavailable"
    DUPLICATE_APP_DECISION = "duplicate_app_decision"

class ValidationResult(BaseModel):
    ok: bool
    stage: ValidationStage
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    grounding_hint: Optional[str] = None

    def to_dict(self) -> dict:
        """Return structured dictionary representation of validation result."""
        return self.model_dump()


def validate_schema(raw_action: dict) -> Tuple[ValidationResult, Optional[GovernanceAction]]:
    if not isinstance(raw_action, dict):
        return ValidationResult(
            ok=False,
            stage=ValidationStage.SCHEMA,
            error_code=ValidationErrorCode.SCHEMA_PARSE_ERROR,
            error_message=f"Expected dict action payload, got {type(raw_action).__name__}",
            grounding_hint="Pass a dict matching {'app_decisions': {...}}.",
        ), None
    try:
        action = GovernanceAction.model_validate(raw_action)
        return ValidationResult(ok=True, stage=ValidationStage.SCHEMA), action
    except ValidationError as e:
        return ValidationResult(
            ok=False,
            stage=ValidationStage.SCHEMA,
            error_code=ValidationErrorCode.SCHEMA_PARSE_ERROR,
            error_message=str(e),
            grounding_hint="Ensure every app_decision includes valid fields matching AppDecision schema.",
        ), None

def validate_semantics(state: EnvironmentState, action: GovernanceAction) -> ValidationResult:
    EPSILON = 1e-4

    for app_id, decision in action.app_decisions.items():
        if app_id not in state.applications:
            return ValidationResult(
                ok=False, stage=ValidationStage.SEMANTIC, error_code=ValidationErrorCode.UNKNOWN_APP,
                error_message=f"Unknown app: {app_id}",
                grounding_hint=f"Valid apps are: {list(state.applications.keys())}"
            )

        app_state = state.applications[app_id]
        valid_models = list(app_state.available_models.keys())

        if decision.strategy == "rollback":
            if not app_state.deployment.rollback_reference_config:
                return ValidationResult(
                    ok=False, stage=ValidationStage.SEMANTIC, error_code=ValidationErrorCode.ROLLBACK_UNAVAILABLE,
                    error_message=f"No rollback reference config stored for app: {app_id}",
                    grounding_hint="Deploy a stable model first or use canary_fraction=0.0 instead of strategy='rollback'."
                )
        else:
            main_model = decision.target_model
            if main_model and main_model not in valid_models:
                return ValidationResult(
                    ok=False, stage=ValidationStage.SEMANTIC, error_code=ValidationErrorCode.UNKNOWN_MODEL,
                    error_message=f"Unknown target model: {main_model}", grounding_hint=f"Valid models: {valid_models}"
                )

            if not math.isfinite(decision.canary_fraction) or not (0.0 <= decision.canary_fraction <= 1.0):
                return ValidationResult(
                    ok=False, stage=ValidationStage.SEMANTIC, error_code=ValidationErrorCode.INVALID_TRAFFIC_SPLIT,
                    error_message=f"Invalid canary_fraction: {decision.canary_fraction}",
                    grounding_hint="canary_fraction must be a finite float in [0.0, 1.0]."
                )

            if not math.isfinite(decision.shadow_fraction) or not (0.0 <= decision.shadow_fraction <= 1.0):
                return ValidationResult(
                    ok=False, stage=ValidationStage.SEMANTIC, error_code=ValidationErrorCode.TRAFFIC_CAPACITY_EXCEEDED,
                    error_message=f"Invalid shadow_fraction: {decision.shadow_fraction}",
                    grounding_hint="shadow_fraction must be a finite float in [0.0, 1.0]."
                )

        if decision.safety_filter_level not in ALLOWED_FILTER_LEVELS:
            return ValidationResult(
                ok=False, stage=ValidationStage.SEMANTIC, error_code=ValidationErrorCode.INVALID_FILTER_LEVEL,
                error_message=f"Invalid filter level: {decision.safety_filter_level}",
                grounding_hint=f"Allowed values: {ALLOWED_FILTER_LEVELS}"
            )

        if not math.isfinite(decision.human_review_rate) or decision.human_review_rate < 0.0 or decision.human_review_rate > 1.0:
            return ValidationResult(
                ok=False, stage=ValidationStage.SEMANTIC, error_code=ValidationErrorCode.INVALID_REVIEW_LEVEL,
                error_message=f"Invalid human_review_rate: {decision.human_review_rate}",
                grounding_hint="human_review_rate must be a finite float in [0.0, 1.0]."
            )

    return ValidationResult(ok=True, stage=ValidationStage.SEMANTIC)
