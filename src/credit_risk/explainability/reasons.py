"""Phase 12 - deterministic reason codes from SHAP values.

Reason codes must be **derived**, never written. Every phrase below is a
template attached to a feature and filled from that applicant's own SHAP
contribution; nothing is generated, and no language model is involved. If a
feature has no template, the platform says the feature name rather than
inventing an explanation for it.

Two applicants with identical inputs always receive identical reason codes -
that is what "deterministic" buys, and it is a hard requirement in any setting
where a decline has to be explained twice the same way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

#: feature -> (phrase when it raises risk, phrase when it lowers risk)
REASON_TEMPLATES: dict[str, tuple[str, str]] = {
    "EXT_SOURCE_MEAN": ("Weak external credit score", "Strong external credit score"),
    "EXT_SOURCE_MIN": ("Weak worst-case external score", "Solid worst-case external score"),
    "EXT_SOURCE_MAX": ("Weak best-case external score", "Strong best-case external score"),
    "EXT_SOURCE_1": ("Weak external score (source 1)", "Strong external score (source 1)"),
    "EXT_SOURCE_2": ("Weak external score (source 2)", "Strong external score (source 2)"),
    "EXT_SOURCE_3": ("Weak external score (source 3)", "Strong external score (source 3)"),
    "EXT_SOURCE_COUNT": ("Few external scores available", "Several external scores available"),
    "CREDIT_INCOME_RATIO": ("High credit-to-income ratio", "Moderate credit-to-income ratio"),
    "ANNUITY_INCOME_RATIO": ("High repayment burden vs income", "Comfortable repayment burden"),
    "CREDIT_TERM": ("Short term, heavy instalments", "Instalment load spread over a long term"),
    "CREDIT_GOODS_RATIO": ("Credit exceeds the goods value", "Credit well covered by the goods"),
    "DOWN_PAYMENT_RATIO": ("Little or no down payment", "Substantial down payment"),
    "AGE_YEARS": ("Younger applicant profile", "Older, more established profile"),
    "EMPLOYED_YEARS": ("Short employment history", "Long employment history"),
    "FLAG_DAYS_EMPLOYED_ANOMALY": ("No recorded employment", "Employment on record"),
    "EMPLOYED_LIFE_RATIO": ("Small share of life in current job", "Stable long-term employment"),
    "INCOME_PER_PERSON": ("Low income per household member", "Comfortable income per member"),
    "AMT_INCOME_TOTAL": ("Low declared income", "High declared income"),
    "AMT_CREDIT": ("Large credit amount requested", "Modest credit amount requested"),
    "AMT_ANNUITY": ("High annuity commitment", "Low annuity commitment"),
    "DOCUMENT_COUNT": ("Few supporting documents", "Well-documented application"),
    "CONTACT_COUNT": ("Few contact channels provided", "Several contact channels provided"),
    "REGION_MISMATCH_COUNT": ("Registered and working addresses differ", "Consistent addresses"),
    "CHILDREN_RATIO": ("High dependant ratio", "Low dependant ratio"),
    "BUREAU_COUNT": ("Many bureau credits on file", "Few bureau credits on file"),
    "BUREAU_ACTIVE_COUNT": ("Several credits still open elsewhere", "Few open credits elsewhere"),
    "BUREAU_ACTIVE_RATIO": ("Most external credits still open", "Most external credits settled"),
    "BUREAU_DEBT_CREDIT_RATIO": ("High outstanding external debt", "Low outstanding external debt"),
    "BUREAU_AMT_DEBT_TOTAL": ("Large external debt balance", "Small external debt balance"),
    "BUREAU_DAY_OVERDUE_MAX": (
        "Currently overdue at another lender",
        "No current external arrears",
    ),
    "BUREAU_OVERDUE_ACCOUNT_COUNT": ("Accounts in arrears elsewhere", "No accounts in arrears"),
    "BUREAU_AMT_OVERDUE_MAX": ("Severe past external arrears", "No severe past arrears"),
    "BUREAU_RECENT_12M_COUNT": (
        "Several new credits in the last year",
        "Little recent credit seeking",
    ),
    "BUREAU_BAD_DEBT_COUNT": ("Bad debt recorded at the bureau", "No bad debt on record"),
    "BUREAU_DAYS_CREDIT_MIN": ("Short credit history", "Long credit history"),
    "BB_DPD_RATIO": ("Frequent delinquency in bureau history", "Clean bureau payment history"),
    "BB_WORST_STATUS": ("Serious past delinquency on file", "No serious past delinquency"),
    "BB_RECENT_12M_DPD_MONTHS": ("Recent months in arrears", "No recent arrears"),
    "PREV_COUNT": ("Many previous applications", "Few previous applications"),
    "PREV_REFUSAL_RATE": ("Often refused previously", "Rarely refused previously"),
    "PREV_APPROVAL_RATE": ("Low prior approval rate", "Strong prior approval record"),
    "PREV_REFUSED_COUNT": ("Previous applications refused", "No previous refusals"),
    "PREV_RECENT_12M_COUNT": ("Several recent applications", "Little recent application activity"),
    "PREV_CREDIT_APPLICATION_RATIO": (
        "Granted far less than requested",
        "Requests usually granted",
    ),
    "INST_LATE_RATIO": ("Frequent late instalments", "Consistently punctual instalments"),
    "INST_DPD_MEAN": ("Habitually late payments", "Payments made on time"),
    "INST_DPD_MAX": ("Severe past payment delay", "No severe payment delay"),
    "INST_LATE_30_COUNT": ("Instalments over 30 days late", "No instalments over 30 days late"),
    "INST_LATE_60_COUNT": ("Instalments over 60 days late", "No instalments over 60 days late"),
    "INST_PAYMENT_RATIO_MEAN": ("Habitual underpayment", "Pays the full instalment"),
    "INST_UNDERPAY_COUNT": ("Repeated underpayments", "No underpayments"),
    "INST_RECENT_12M_LATE_COUNT": ("Recent late payments", "No recent late payments"),
    "INST_EARLY_DAYS_MEAN": ("Rarely pays ahead of schedule", "Frequently pays ahead of schedule"),
    "CC_UTILISATION_MEAN": ("High credit card utilisation", "Low credit card utilisation"),
    "CC_UTILISATION_MAX": ("Card has been maxed out", "Card never close to its limit"),
    "CC_SK_DPD_MAX": ("Card payments have fallen behind", "Card payments always on time"),
    "CC_DPD_MONTHS": ("Months spent in card arrears", "No card arrears"),
    "CC_DRAWINGS_ATM_SUM": ("Heavy ATM cash advances", "Little cash-advance activity"),
    "POS_SK_DPD_MAX": ("Past arrears on a POS/cash loan", "No arrears on POS/cash loans"),
    "POS_DPD_RATIO": ("Frequent POS/cash arrears", "Clean POS/cash payment record"),
    "POS_RECENT_12M_DPD_MONTHS": ("Recent POS/cash arrears", "No recent POS/cash arrears"),
    "HAS_BUREAU_HISTORY": ("No credit bureau file", "Credit bureau file available"),
    "HAS_INSTALLMENTS_PAYMENTS_HISTORY": ("No repayment history", "Repayment history available"),
    "HAS_PREVIOUS_APPLICATION_HISTORY": ("No prior relationship", "Existing prior relationship"),
    "NAME_EDUCATION_TYPE": ("Education level associated with higher risk", "Higher education"),
    "NAME_INCOME_TYPE": ("Income type associated with higher risk", "Stable income type"),
    "OCCUPATION_TYPE": ("Occupation associated with higher risk", "Lower-risk occupation"),
    "ORGANIZATION_TYPE": ("Employer type associated with higher risk", "Lower-risk employer type"),
    "NAME_FAMILY_STATUS": ("Family status associated with higher risk", "Lower-risk family status"),
    "CODE_GENDER": ("Demographic attribute", "Demographic attribute"),
    "DAYS_BIRTH": ("Younger applicant profile", "Older, more established profile"),
    "DAYS_ID_PUBLISH": ("Identity document recently reissued", "Long-standing identity document"),
    "DAYS_LAST_PHONE_CHANGE": ("Phone number changed recently", "Stable phone number"),
    "YEARS_LAST_PHONE_CHANGE": ("Phone number changed recently", "Stable phone number"),
    "REGION_RATING_CLIENT": ("Higher-risk region rating", "Lower-risk region rating"),
    "REGION_RATING_CLIENT_W_CITY": ("Higher-risk region rating", "Lower-risk region rating"),
}

#: Attributes that must never be surfaced as a *reason* for a decision, even
#: when the model uses them. Naming them in a decline rationale is a legal and
#: ethical problem regardless of their statistical contribution.
SUPPRESSED_FROM_REASONS: frozenset[str] = frozenset(
    {"CODE_GENDER", "DAYS_BIRTH", "AGE_YEARS", "NAME_FAMILY_STATUS", "CNT_CHILDREN"}
)


@dataclass(frozen=True)
class ReasonCode:
    """One driver of one applicant's score."""

    feature: str
    value: Any
    contribution: float
    direction: str
    phrase: str
    rank: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "value": None if pd.isna(self.value) else self.value,
            "contribution": self.contribution,
            "direction": self.direction,
            "reason": self.phrase,
            "rank": self.rank,
        }


def phrase_for(feature: str, increases_risk: bool) -> str:
    """Look up the template; fall back to naming the feature, never inventing."""
    template = REASON_TEMPLATES.get(feature)
    if template is None:
        movement = "raises" if increases_risk else "lowers"
        return f"{feature} {movement} the score"
    return template[0] if increases_risk else template[1]


def reason_codes(
    shap_values: np.ndarray,
    features: pd.Series,
    top_n: int = 5,
    suppress: frozenset[str] = SUPPRESSED_FROM_REASONS,
) -> dict[str, list[dict[str, Any]]]:
    """Top risk-increasing and risk-reducing drivers for one applicant.

    ``shap_values`` must be aligned to ``features`` and expressed in log-odds
    space, where positive means "pushes risk up".
    """
    values = np.asarray(shap_values, dtype=float).ravel()
    if values.shape[0] != len(features):
        raise ValueError(
            f"shap values ({values.shape[0]}) and features ({len(features)}) misaligned"
        )

    order = np.argsort(-np.abs(values))
    increasing: list[ReasonCode] = []
    decreasing: list[ReasonCode] = []
    for position in order:
        name = str(features.index[position])
        if name in suppress:
            continue
        contribution = float(values[position])
        if contribution == 0.0:
            continue
        target = increasing if contribution > 0 else decreasing
        if len(target) >= top_n:
            continue
        target.append(
            ReasonCode(
                feature=name,
                value=features.iloc[position],
                contribution=contribution,
                direction="increases_risk" if contribution > 0 else "reduces_risk",
                phrase=phrase_for(name, contribution > 0),
                rank=len(target) + 1,
            )
        )
        if len(increasing) >= top_n and len(decreasing) >= top_n:
            break

    return {
        "risk_increasing": [code.to_dict() for code in increasing],
        "risk_reducing": [code.to_dict() for code in decreasing],
    }


def template_coverage(
    feature_names: list[str], importance: dict[str, float] | None = None
) -> dict[str, Any]:
    """How much cumulative model importance has a human-written phrase.

    Published so the gap is visible: an uncovered feature still produces a
    reason, but a mechanical one.
    """
    covered = [name for name in feature_names if name in REASON_TEMPLATES]
    total_importance = sum(importance.values()) if importance else 0.0
    covered_importance = (
        sum(value for name, value in importance.items() if name in REASON_TEMPLATES)
        if importance
        else 0.0
    )
    return {
        "features": len(feature_names),
        "with_template": len(covered),
        "coverage": len(covered) / len(feature_names) if feature_names else 0.0,
        "importance_coverage": (
            covered_importance / total_importance if total_importance else None
        ),
        "importance_target": 0.90,
        "importance_target_met": (
            covered_importance / total_importance >= 0.90 if total_importance else None
        ),
        "suppressed": sorted(SUPPRESSED_FROM_REASONS & set(feature_names)),
    }
