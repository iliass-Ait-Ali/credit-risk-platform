"""Phase 13 - the counterfactual explorer.

What this does: change one or more inputs, re-score the applicant, and report how
the model's output moves.

What this is **not**, stated once here and repeated in every output:

- It is **not a causal claim.** "Raising income by 20% lowers modelled risk by
  0.03" says something about the model, not about the person. The model learned
  associations in one lender's historical population; nothing in it identifies
  what would happen if a real applicant's income actually changed.
- It is **not advice.** Nothing here should be shown to an applicant as a set of
  steps to obtain credit.
- It is **not a guarantee.** A different model, or the same model retrained,
  would produce different numbers.

Search is restricted to features declared *actionable*. Nudging `AGE_YEARS` to
see the score move is a fairness probe, not a counterfactual, and mixing the two
in one interface invites the wrong reading.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

DISCLAIMER = (
    "COUNTERFACTUAL MODEL SCENARIO - shows how this model responds to a changed "
    "input. Not a causal effect, not financial advice, not a guarantee."
)

Direction = Literal["increase", "decrease", "either"]


@dataclass(frozen=True)
class ActionableFeature:
    """A feature the explorer is allowed to vary, and how far.

    ``bounds`` are multiplicative for amounts and additive for counts; the
    distinction is recorded per feature so the UI cannot silently apply the
    wrong one.
    """

    name: str
    kind: Literal["multiplicative", "additive"]
    lower: float
    upper: float
    direction: Direction
    label: str
    note: str = ""

    def grid(self, current: float, steps: int = 9) -> np.ndarray:
        if self.kind == "multiplicative":
            factors = np.linspace(self.lower, self.upper, steps)
            values = current * factors
        else:
            values = current + np.linspace(self.lower, self.upper, steps)
        if self.direction == "increase":
            values = values[values >= current]
        elif self.direction == "decrease":
            values = values[values <= current]
        return np.unique(np.round(values, 6))


#: Only these may be varied. Everything else - age, gender, family status,
#: bureau history - is either immutable, protected, or not the applicant's to
#: change, and offering a "what if you were younger" slider would be indefensible.
ACTIONABLE: tuple[ActionableFeature, ...] = (
    ActionableFeature(
        name="AMT_CREDIT",
        kind="multiplicative",
        lower=0.5,
        upper=1.5,
        direction="either",
        label="Requested credit amount",
        note="the single most actionable term of the application itself",
    ),
    ActionableFeature(
        name="AMT_ANNUITY",
        kind="multiplicative",
        lower=0.6,
        upper=1.4,
        direction="either",
        label="Annuity (instalment size)",
        note="moves with term length at a fixed credit amount",
    ),
    ActionableFeature(
        name="AMT_GOODS_PRICE",
        kind="multiplicative",
        lower=0.7,
        upper=1.3,
        direction="either",
        label="Price of the financed goods",
    ),
    ActionableFeature(
        name="AMT_INCOME_TOTAL",
        kind="multiplicative",
        lower=0.8,
        upper=1.5,
        direction="either",
        label="Declared income",
        note="included because income verification can correct a mis-declaration",
    ),
)

#: Features whose derived children must be recomputed when a parent changes.
#: Without this the explorer would report a change in `AMT_CREDIT` while leaving
#: `CREDIT_INCOME_RATIO` at its old value - an incoherent applicant that the
#: model would score meaninglessly.
DERIVED_RULES: dict[str, Any] = {
    "CREDIT_INCOME_RATIO": lambda row: _safe_div(row["AMT_CREDIT"], row["AMT_INCOME_TOTAL"]),
    "ANNUITY_INCOME_RATIO": lambda row: _safe_div(row["AMT_ANNUITY"], row["AMT_INCOME_TOTAL"]),
    "CREDIT_TERM": lambda row: _safe_div(row["AMT_ANNUITY"], row["AMT_CREDIT"]),
    "CREDIT_GOODS_RATIO": lambda row: _safe_div(row["AMT_CREDIT"], row["AMT_GOODS_PRICE"]),
    "DOWN_PAYMENT_RATIO": lambda row: _safe_div(
        row["AMT_GOODS_PRICE"] - row["AMT_CREDIT"], row["AMT_GOODS_PRICE"]
    ),
    "INCOME_PER_PERSON": lambda row: _safe_div(
        row["AMT_INCOME_TOTAL"], row.get("CNT_FAM_MEMBERS")
    ),
    "CREDIT_PER_PERSON": lambda row: _safe_div(
        row["AMT_CREDIT"], row.get("CNT_FAM_MEMBERS")
    ),
}


def _safe_div(numerator: Any, denominator: Any) -> float:
    try:
        n, d = float(numerator), float(denominator)
    except (TypeError, ValueError):
        return float("nan")
    return n / d if d not in (0.0,) and d == d else float("nan")


def apply_change(row: pd.Series, changes: dict[str, float]) -> pd.Series:
    """Apply changes and recompute every derived feature that depends on them.

    Skipping the recomputation is the classic counterfactual bug: the model sees
    a higher credit amount alongside an unchanged credit-to-income ratio, which
    is not a person.
    """
    updated = row.copy()
    for name, value in changes.items():
        if name not in updated.index:
            raise KeyError(f"{name} is not a feature of this applicant")
        updated[name] = value
    for name, rule in DERIVED_RULES.items():
        if name in updated.index:
            try:
                updated[name] = rule(updated)
            except (KeyError, TypeError):
                continue
    return updated


def scan_feature(
    model: Any,
    row: pd.Series,
    feature: ActionableFeature,
    steps: int = 9,
) -> pd.DataFrame:
    """Sweep one actionable feature and record how modelled risk responds."""
    current_value = row.get(feature.name)
    if current_value is None or pd.isna(current_value):
        return pd.DataFrame()

    values = feature.grid(float(current_value), steps=steps)
    if values.size == 0:
        return pd.DataFrame()

    frame = pd.DataFrame([apply_change(row, {feature.name: value}) for value in values])
    risks = model.predict_risk(frame)
    baseline = float(model.predict_risk(pd.DataFrame([row]))[0])
    return pd.DataFrame(
        {
            "feature": feature.name,
            "label": feature.label,
            "value": values,
            "relative_change": values / float(current_value) - 1.0,
            "risk": risks,
            "risk_delta": risks - baseline,
        }
    )


@dataclass
class CounterfactualResult:
    """Everything the explorer found for one applicant."""

    baseline_risk: float
    baseline_band: str
    baseline_decision: str
    scans: list[dict[str, Any]] = field(default_factory=list)
    decision_changes: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_risk": self.baseline_risk,
            "baseline_band": self.baseline_band,
            "baseline_decision": self.baseline_decision,
            "scans": self.scans,
            "decision_changes": self.decision_changes,
            "disclaimer": DISCLAIMER,
        }


def explore(
    model: Any,
    row: pd.Series,
    policy: Any,
    features: tuple[ActionableFeature, ...] = ACTIONABLE,
    steps: int = 9,
) -> CounterfactualResult:
    """Sweep every actionable feature and report where the decision would flip."""
    baseline_risk = float(model.predict_risk(pd.DataFrame([row]))[0])
    baseline = policy.decide(baseline_risk)
    result = CounterfactualResult(
        baseline_risk=baseline_risk,
        baseline_band=baseline["risk_band"],
        baseline_decision=baseline["simulated_decision"],
    )

    for feature in features:
        scan = scan_feature(model, row, feature, steps=steps)
        if scan.empty:
            continue
        result.scans.append(
            {
                "feature": feature.name,
                "label": feature.label,
                "note": feature.note,
                "points": scan.to_dict(orient="records"),
                "max_reduction": float(scan["risk_delta"].min()),
                "max_increase": float(scan["risk_delta"].max()),
            }
        )
        for point in scan.itertuples():
            decision = policy.decide(float(point.risk))["simulated_decision"]
            if decision != result.baseline_decision:
                result.decision_changes.append(
                    {
                        "feature": feature.name,
                        "label": feature.label,
                        "value": float(point.value),
                        "relative_change": float(point.relative_change),
                        "risk": float(point.risk),
                        "from_decision": result.baseline_decision,
                        "to_decision": decision,
                    }
                )
                break  # first crossing per feature is the informative one

    return result
