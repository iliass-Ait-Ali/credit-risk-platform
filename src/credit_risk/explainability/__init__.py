"""Explainability (Phase 12): deterministic reason codes over SHAP values."""

from credit_risk.explainability.counterfactual import (
    ACTIONABLE,
    ActionableFeature,
    CounterfactualResult,
    apply_change,
    explore,
    scan_feature,
)
from credit_risk.explainability.reasons import (
    REASON_TEMPLATES,
    SUPPRESSED_FROM_REASONS,
    ReasonCode,
    phrase_for,
    reason_codes,
    template_coverage,
)
from credit_risk.explainability.shap_explainer import ShapExplainer, build_explainer

__all__ = [
    "ACTIONABLE",
    "ActionableFeature",
    "CounterfactualResult",
    "apply_change",
    "explore",
    "scan_feature",
    "REASON_TEMPLATES",
    "SUPPRESSED_FROM_REASONS",
    "ReasonCode",
    "ShapExplainer",
    "build_explainer",
    "phrase_for",
    "reason_codes",
    "template_coverage",
]
