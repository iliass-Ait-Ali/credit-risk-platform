"""Versioned rules separating serving features from fairness-evaluation fields."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import yaml
from credit_risk.config.paths import PATHS


@dataclass(frozen=True)
class FeaturePolicy:
    version: str
    serving_exclusions: tuple[str, ...]
    fairness_only: tuple[str, ...]
    proxy_risk_monitored: tuple[str, ...]


def load_feature_policy() -> FeaturePolicy:
    payload = yaml.safe_load(
        (PATHS.configs / "feature_policy.yaml").read_text(encoding="utf-8")
    )
    return FeaturePolicy(
        version=str(payload["version"]),
        serving_exclusions=tuple(payload["serving_exclusions"]),
        fairness_only=tuple(payload["fairness_only"]),
        proxy_risk_monitored=tuple(payload["proxy_risk_monitored"]),
    )


def serving_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return model inputs with policy exclusions removed."""
    return frame.drop(columns=list(load_feature_policy().serving_exclusions), errors="ignore")


def fairness_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return identifiers, label, and designated evaluation attributes only."""
    policy = load_feature_policy()
    columns = [
        column
        for column in ("SK_ID_CURR", "TARGET", *policy.fairness_only)
        if column in frame.columns
    ]
    return frame.loc[:, columns].copy()
