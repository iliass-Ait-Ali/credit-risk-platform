"""Phase 6 - the champion/challenger field.

Every candidate is declared once, with the pipeline flavour it needs and a
one-line statement of why it is in the field. All of them see the identical
split and the identical feature layout, so the comparison is fair.

**No class weighting.** V0 used ``class_weight='balanced'`` everywhere, which
inflated its scores 4.9x and made them uninterpretable as probabilities
(ADR-018). Here the models are fitted on the natural class balance and the
imbalance is handled where it belongs: at the decision threshold (Phase 11),
after calibration (Phase 9).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from credit_risk.pipelines.preprocessing import PipelineKind


@dataclass(frozen=True)
class Candidate:
    """One model in the champion/challenger field."""

    name: str
    family: str
    pipeline_kind: PipelineKind
    rationale: str
    params: dict[str, Any] = field(default_factory=dict)
    requires: str | None = None

    def build(self, seed: int) -> Any:
        """Instantiate the estimator. Imports are local so a missing optional
        dependency disables one candidate rather than the whole module."""
        params = dict(self.params)
        if self.family == "dummy":
            from sklearn.dummy import DummyClassifier

            return DummyClassifier(strategy="prior", **params)
        if self.family == "logistic_regression":
            from sklearn.linear_model import LogisticRegression

            return LogisticRegression(random_state=seed, **params)
        if self.family == "decision_tree":
            from sklearn.tree import DecisionTreeClassifier

            return DecisionTreeClassifier(random_state=seed, **params)
        if self.family == "random_forest":
            from sklearn.ensemble import RandomForestClassifier

            return RandomForestClassifier(random_state=seed, **params)
        if self.family == "xgboost":
            from xgboost import XGBClassifier

            return XGBClassifier(random_state=seed, **params)
        if self.family == "lightgbm":
            from lightgbm import LGBMClassifier

            return LGBMClassifier(random_state=seed, **params)
        if self.family == "catboost":
            from catboost import CatBoostClassifier

            return CatBoostClassifier(random_state=seed, **params)
        raise ValueError(f"unknown model family {self.family!r}")


CANDIDATES: tuple[Candidate, ...] = (
    Candidate(
        name="dummy_prior",
        family="dummy",
        pipeline_kind="tree",
        rationale=(
            "the floor. Predicts the base rate for everyone: ROC-AUC 0.5 by "
            "construction, but a *better* Brier score than a badly calibrated "
            "model - which is exactly why Brier alone never selects a champion"
        ),
    ),
    Candidate(
        name="logistic_regression",
        family="logistic_regression",
        pipeline_kind="linear",
        rationale=(
            "the interpretable linear reference and the closest ML analogue of a "
            "scorecard; needs imputation, one-hot encoding and scaling"
        ),
        # n_jobs is inert for lbfgs in scikit-learn >= 1.8 and warns; omitted.
        params={"max_iter": 1000},
    ),
    Candidate(
        name="decision_tree",
        family="decision_tree",
        pipeline_kind="tree",
        rationale="single-tree reference; shows how much of the lift is ensembling",
        params={"max_depth": 8, "min_samples_leaf": 200},
    ),
    Candidate(
        name="random_forest",
        family="random_forest",
        pipeline_kind="tree",
        rationale="bagged trees; strong out of the box but produces the largest artefact",
        params={
            "n_estimators": 300,
            "max_depth": 12,
            "min_samples_leaf": 50,
            "n_jobs": -1,
        },
    ),
    Candidate(
        name="xgboost",
        family="xgboost",
        pipeline_kind="tree",
        rationale="gradient boosting reference implementation; native NaN handling",
        params={
            "n_estimators": 400,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "eval_metric": "auc",
            "n_jobs": -1,
            "tree_method": "hist",
        },
    ),
    Candidate(
        name="lightgbm",
        family="lightgbm",
        pipeline_kind="tree",
        rationale=(
            "the V0 champion's family, retrained without class weighting on the "
            "full relational feature set - the direct before/after comparison"
        ),
        params={
            "n_estimators": 400,
            "learning_rate": 0.05,
            "max_depth": 6,
            "num_leaves": 31,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "n_jobs": -1,
            "verbose": -1,
        },
    ),
    Candidate(
        name="catboost",
        family="catboost",
        pipeline_kind="tree",
        rationale="ordered boosting; historically well calibrated out of the box",
        params={"iterations": 400, "learning_rate": 0.05, "depth": 6, "verbose": 0},
    ),
)


def candidate(name: str) -> Candidate:
    for entry in CANDIDATES:
        if entry.name == name:
            return entry
    raise KeyError(f"unknown candidate {name!r}")
