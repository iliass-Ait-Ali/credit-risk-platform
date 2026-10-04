"""Phase 10 - the simulated decision policy engine.

Prediction and decision are separate components on purpose:

    applicant -> model -> calibrated risk -> policy -> simulated action

The model answers "how likely is payment difficulty?". The policy answers "what
should happen?", and that second question depends on appetite, pricing, capacity
and regulation - none of which are in this dataset.

**Every decision this module produces is simulated.** The Home Credit release
contains no lender underwriting policy, no pricing and no approval history, so
nothing here is or approximates a real lending decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

Action = Literal["ACCEPT", "MANUAL_REVIEW", "DECLINE"]
Band = Literal["LOW", "MEDIUM", "HIGH", "VERY_HIGH"]

SIMULATED = "SIMULATED - not a real lending decision"


@dataclass(frozen=True)
class RiskBand:
    """One risk band and the action it triggers."""

    name: Band
    upper: float
    action: Action
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "band": self.name,
            "upper_exclusive": self.upper,
            "action": self.action,
            "description": self.description,
        }


@dataclass(frozen=True)
class DecisionPolicy:
    """A versioned, configurable band policy over calibrated risk.

    Bands are ordered and their upper bounds are exclusive; the last band must be
    unbounded (``inf``) so that every probability lands somewhere.
    """

    version: str
    bands: tuple[RiskBand, ...]
    review_threshold: float
    decline_threshold: float
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.bands:
            raise ValueError("a policy needs at least one band")
        uppers = [band.upper for band in self.bands]
        if uppers != sorted(uppers):
            raise ValueError("band upper bounds must be ascending")
        if uppers[-1] != float("inf"):
            raise ValueError("the last band must be unbounded (inf)")
        if not 0 < self.review_threshold <= self.decline_threshold:
            raise ValueError("thresholds must satisfy 0 < review <= decline")

    def band_for(self, risk: float) -> RiskBand:
        for band in self.bands:
            if risk < band.upper:
                return band
        return self.bands[-1]

    def decide(self, risk: float) -> dict[str, Any]:
        """Band + simulated action for one calibrated probability."""
        if not 0.0 <= risk <= 1.0:
            raise ValueError(f"risk must be a probability in [0, 1], got {risk}")
        band = self.band_for(risk)
        return {
            "risk_probability": float(risk),
            "risk_band": band.name,
            "simulated_decision": band.action,
            "policy_version": self.version,
            "disclaimer": SIMULATED,
        }

    def decide_batch(self, risks: np.ndarray | pd.Series) -> pd.DataFrame:
        values = np.asarray(risks, dtype=float).ravel()
        if values.size and (values.min() < 0 or values.max() > 1):
            raise ValueError("risks must be probabilities in [0, 1]")
        edges = [band.upper for band in self.bands[:-1]]
        index = np.digitize(values, edges, right=False)
        return pd.DataFrame(
            {
                "risk_probability": values,
                "risk_band": [self.bands[i].name for i in index],
                "simulated_decision": [self.bands[i].action for i in index],
                "policy_version": self.version,
            }
        )

    def action_rates(self, risks: np.ndarray | pd.Series) -> dict[str, float]:
        decisions = self.decide_batch(risks)["simulated_decision"]
        counts = decisions.value_counts(normalize=True)
        return {action: float(counts.get(action, 0.0)) for action in
                ("ACCEPT", "MANUAL_REVIEW", "DECLINE")}

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "review_threshold": self.review_threshold,
            "decline_threshold": self.decline_threshold,
            "bands": [band.to_dict() for band in self.bands],
            "notes": self.notes,
            "disclaimer": SIMULATED,
            "metadata": self.metadata,
        }


def build_policy(
    review_threshold: float,
    decline_threshold: float,
    version: str,
    notes: str = "",
    metadata: dict[str, Any] | None = None,
) -> DecisionPolicy:
    """Construct the four-band policy from two thresholds.

    LOW / MEDIUM split at half the review threshold, purely so the accepted
    population can be reported in two tiers; only the review and decline
    thresholds change any action.
    """
    # Checked here as well as in DecisionPolicy so the error names the real
    # problem rather than the band ordering it happens to break first.
    if not 0 < review_threshold <= decline_threshold:
        raise ValueError(
            f"thresholds must satisfy 0 < review <= decline, got "
            f"review={review_threshold}, decline={decline_threshold}"
        )
    return DecisionPolicy(
        version=version,
        review_threshold=review_threshold,
        decline_threshold=decline_threshold,
        bands=(
            RiskBand(
                name="LOW",
                upper=review_threshold / 2,
                action="ACCEPT",
                description="well inside appetite",
            ),
            RiskBand(
                name="MEDIUM",
                upper=review_threshold,
                action="ACCEPT",
                description="inside appetite, monitored",
            ),
            RiskBand(
                name="HIGH",
                upper=decline_threshold,
                action="MANUAL_REVIEW",
                description="routed to a human analyst",
            ),
            RiskBand(
                name="VERY_HIGH",
                upper=float("inf"),
                action="DECLINE",
                description="outside simulated appetite",
            ),
        ),
        notes=notes,
        metadata=metadata or {},
    )
