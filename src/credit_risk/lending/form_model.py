"""A risk model trained only on what the CrediFlow application form collects.

The Home Credit champion needs 234 columns - bureau history, external scores,
housing attributes - that a consumer form cannot supply. Fed the form's fields
alone it returns ~3% risk for everyone, so it cannot serve this product. This
model is trained on the *same* Home Credit data and the *same* canonical splits,
restricted to inputs the form genuinely provides:

- **scale-free ratios only.** Absolute amounts in the Home Credit release are in an
  unspecified currency, so ``AMT_INCOME_TOTAL`` in MAD would not mean what it
  meant in training. Ratios transfer; magnitudes do not.
- **no age, gender, family status or dependants.** They are legitimate risk
  correlates in this dataset and exactly the attributes a customer-facing decline
  must not rest on. The fairness analysis of the V1 model already flags them.
- **monotone constraints** on the affordability ratios and employment length: a
  larger repayment burden can never lower the score, whatever a sparse tail of
  the training data happens to say.

Its discrimination is modest by construction (see the generated metrics). It is a
risk-ranking aid *behind* the written affordability rules, not a replacement for
them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from credit_risk.calibration.calibrate import SigmoidCalibrator
from credit_risk.config.paths import PATHS
from credit_risk.decisioning.policy import DecisionPolicy, RiskBand
from credit_risk.explainability.reasons import REASON_TEMPLATES, SUPPRESSED_FROM_REASONS
from credit_risk.lending.policy import Reason
from credit_risk.utils.hashing import file_digest

MODEL_NAME = "application_form_lgbm"
FEATURE_SCHEMA_VERSION = "application-form-v1"
POLICY_VERSION = "application-form-policy-v1"

#: ``CREDIT_TERM`` (instalment / credit) is deliberately NOT a feature. In the Home
#: Credit data it encodes the lender's own product and pricing tiers - it carried 71%
#: of an earlier model's gain and made predicted risk jump erratically between
#: terms (36 -> 48 months halved it). For a customer who simply picks a term it
#: means nothing, and it is a deterministic function of the term they chose.
NUMERIC: tuple[str, ...] = (
    "CREDIT_INCOME_RATIO",
    "ANNUITY_INCOME_RATIO",
    "EMPLOYED_YEARS",
)
CATEGORICAL: tuple[str, ...] = ("NAME_INCOME_TYPE",)
FEATURES: tuple[str, ...] = NUMERIC + CATEGORICAL
INCOME_TYPES: tuple[str, ...] = ("Working", "Commercial associate", "Pensioner", "State servant")
MONOTONE: dict[str, int] = {
    "CREDIT_INCOME_RATIO": 1,
    "ANNUITY_INCOME_RATIO": 1,
    "EMPLOYED_YEARS": -1,
}

#: Quantiles of the validation score at which the band edges are placed.
BAND_QUANTILES: dict[str, float] = {"LOW": 0.50, "MEDIUM": 0.92}

#: What the customer can do about each model-driven reason.
FEATURE_ADVICE: dict[str, str] = {
    "CREDIT_INCOME_RATIO": "Apply for a lower amount.",
    "ANNUITY_INCOME_RATIO": "Apply for a lower amount or a longer term.",
    "EMPLOYED_YEARS": "Reapply after more time in your current activity.",
    "NAME_INCOME_TYPE": "Provide additional income information.",
}

ARTIFACT_DIR = "application_model"


def artifact_dir() -> Path:
    return PATHS.artifacts / ARTIFACT_DIR


def application_features(
    *,
    income_type: str,
    assessed_monthly_income: float,
    amount: float,
    payment: float,
    employment_years: float,
) -> dict[str, Any]:
    """Model inputs for one application.

    Income and the instalment are both per-month, matching how the training
    ratios behave (median instalment-to-income 0.18, median term ~20 months).
    """
    if assessed_monthly_income <= 0 or amount <= 0:
        raise ValueError("income and amount must be positive")
    return {
        "CREDIT_INCOME_RATIO": amount / assessed_monthly_income,
        "ANNUITY_INCOME_RATIO": payment / assessed_monthly_income,
        # Pensioners carry the not-employed sentinel in training, which gold turns into NaN.
        "EMPLOYED_YEARS": None if income_type == "Pensioner" else float(employment_years),
        "NAME_INCOME_TYPE": income_type,
    }


def to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=list(FEATURES))
    for column in NUMERIC:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    frame["NAME_INCOME_TYPE"] = pd.Categorical(
        frame["NAME_INCOME_TYPE"], categories=list(INCOME_TYPES)
    )
    return frame


def build_policy(validation_scores: np.ndarray) -> DecisionPolicy:
    """Price the lower 92% by risk; route the riskiest 8% to a human.

    There is deliberately no automatic model-only DECLINE. With a discrimination of
    ~0.60 AUC the model cannot justify refusing a customer on its own: declines come
    from the written rules in :mod:`credit_risk.lending.policy`, where the reason is
    a stated, checkable number. The top band is sent to manual review instead.
    """
    low = float(np.quantile(validation_scores, BAND_QUANTILES["LOW"]))
    medium = float(np.quantile(validation_scores, BAND_QUANTILES["MEDIUM"]))
    return DecisionPolicy(
        version=POLICY_VERSION,
        bands=(
            RiskBand("LOW", low, "ACCEPT", "lowest-risk half of the validation population"),
            RiskBand("MEDIUM", medium, "ACCEPT", "average risk"),
            RiskBand("HIGH", float("inf"), "MANUAL_REVIEW", "riskiest 8%: a human decides"),
        ),
        review_threshold=medium,
        decline_threshold=medium,
        notes="edges are validation-score quantiles 0.50 / 0.92; no automatic model-only decline",
    )


def fit(
    train: tuple[pd.DataFrame, np.ndarray],
    validation: tuple[pd.DataFrame, np.ndarray],
    seed: int = 42,
) -> dict[str, Any]:
    """Fit the booster on train, early-stop and calibrate on validation."""
    from lightgbm import LGBMClassifier, early_stopping

    x_train, y_train = train
    x_valid, y_valid = validation
    model = LGBMClassifier(
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=400,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=1.0,
        reg_lambda=10.0,
        monotone_constraints=[MONOTONE.get(name, 0) for name in FEATURES],
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    model.fit(
        x_train[list(FEATURES)],
        y_train,
        eval_set=[(x_valid[list(FEATURES)], y_valid)],
        eval_metric="auc",
        callbacks=[early_stopping(50, verbose=False)],
    )
    raw_valid = np.asarray(model.predict_proba(x_valid[list(FEATURES)]))[:, 1]
    calibrator = SigmoidCalibrator().fit(raw_valid, y_valid)
    calibrated_valid = calibrator.predict(raw_valid)
    clip = {
        column: (
            float(x_train[column].quantile(0.005)),
            float(x_train[column].quantile(0.995)),
        )
        for column in NUMERIC
    }
    return {
        "model": model,
        "calibrator": calibrator,
        "policy": build_policy(calibrated_valid),
        "clip": clip,
    }


@dataclass(frozen=True)
class FormScore:
    risk: float
    band: str
    action: str
    reasons: tuple[Reason, ...]
    model_version: str
    policy_version: str


class FormRiskModel:
    """Loads and serves the persisted form model; verifies its hash first."""

    def __init__(self, bundle: dict[str, Any], manifest: dict[str, Any]) -> None:
        self.model = bundle["model"]
        self.calibrator = bundle["calibrator"]
        self.policy: DecisionPolicy = bundle["policy"]
        self.clip: dict[str, tuple[float, float]] = bundle["clip"]
        self.manifest = manifest
        self.version: str = manifest["version"]

    @classmethod
    def load(cls, directory: Path | None = None) -> FormRiskModel:
        import joblib

        base = directory or artifact_dir()
        manifest_path = base / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"{manifest_path} missing - run `python scripts/train_application_model.py`"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model_path = base / manifest["artifact"]
        digest = file_digest(model_path)
        if digest != manifest["artifact_sha256"]:
            raise ValueError(
                f"{model_path.name} does not match its recorded hash; refusing to load"
            )
        return cls(joblib.load(model_path), manifest)

    def _prepare(self, features: dict[str, Any]) -> pd.DataFrame:
        frame = to_frame([features])
        for column, (low, high) in self.clip.items():
            frame[column] = frame[column].clip(lower=low, upper=high)
        return frame

    def risk(self, features: dict[str, Any]) -> float:
        frame = self._prepare(features)
        raw = self.model.predict_proba(frame[list(FEATURES)])[:, 1]
        return float(self.calibrator.predict(raw)[0])

    def reasons(self, features: dict[str, Any], limit: int = 3) -> tuple[Reason, ...]:
        """Top risk-raising contributions, in customer wording (exact TreeSHAP)."""
        frame = self._prepare(features)
        contributions = np.asarray(self.model.predict(frame[list(FEATURES)], pred_contrib=True))[0][
            :-1
        ]
        ranked = sorted(zip(FEATURES, contributions, strict=True), key=lambda item: -item[1])
        found: list[Reason] = []
        for name, value in ranked:
            if value <= 0 or name in SUPPRESSED_FROM_REASONS:
                continue
            template = REASON_TEMPLATES.get(name)
            if template is None:
                continue
            found.append(Reason(f"MODEL_{name}", template[0], FEATURE_ADVICE.get(name, "")))
            if len(found) == limit:
                break
        return tuple(found)

    def score(self, features: dict[str, Any]) -> FormScore:
        risk = self.risk(features)
        decision = self.policy.decide(risk)
        action = decision["simulated_decision"]
        return FormScore(
            risk=risk,
            band=decision["risk_band"],
            action=action,
            reasons=self.reasons(features) if action != "ACCEPT" else (),
            model_version=self.version,
            policy_version=self.policy.version,
        )
