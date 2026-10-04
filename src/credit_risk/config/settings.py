"""Typed experiment configuration loaded from ``configs/*.yaml``."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from credit_risk.config.paths import PATHS


@dataclass(frozen=True)
class SplitConfig:
    """Sizes of the canonical three-way split (fractions of the full table)."""

    train: float
    validation: float
    test: float

    def __post_init__(self) -> None:
        total = self.train + self.validation + self.test
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"split fractions must sum to 1.0, got {total}")


@dataclass(frozen=True)
class ExperimentConfig:
    """Canonical experimental protocol shared by every training run."""

    random_seed: int
    target: str
    id_column: str
    primary_metric: str
    secondary_metrics: tuple[str, ...]
    split: SplitConfig
    n_bootstrap: int = 1000
    extras: dict[str, Any] = field(default_factory=dict)


def load_experiment_config(path: Path | str | None = None) -> ExperimentConfig:
    """Load :class:`ExperimentConfig` from YAML.

    Defaults to ``configs/experiment.yaml``.
    """
    config_path = Path(path) if path is not None else PATHS.configs / "experiment.yaml"
    with config_path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle)

    split_raw = raw.pop("split")
    known = {
        "random_seed",
        "target",
        "id_column",
        "primary_metric",
        "secondary_metrics",
        "n_bootstrap",
    }
    extras = {key: value for key, value in raw.items() if key not in known}
    return ExperimentConfig(
        random_seed=int(raw["random_seed"]),
        target=str(raw["target"]),
        id_column=str(raw["id_column"]),
        primary_metric=str(raw["primary_metric"]),
        secondary_metrics=tuple(raw.get("secondary_metrics", ())),
        split=SplitConfig(**split_raw),
        n_bootstrap=int(raw.get("n_bootstrap", 1000)),
        extras=extras,
    )
