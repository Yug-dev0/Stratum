from enum import Enum

class ReviewScope(str, Enum):
    NONE = "none"
    SAMPLE = "sample"
    HIGH_RISK_ONLY = "high_risk_only"
    NEW_MODELS_ONLY = "new_models_only"

class RegulatoryMode(str, Enum):
    NORMAL = "normal"
    STRICT = "strict"
    UNDER_AUDIT = "under_audit"
