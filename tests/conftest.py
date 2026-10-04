"""Shared fixtures.

Fast tests must never touch the multi-GB frozen artefacts; anything that does is
marked ``slow`` and skipped automatically when the artefacts are absent.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from credit_risk.config.paths import PATHS


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture(scope="session")
def separable_scores() -> tuple[np.ndarray, np.ndarray]:
    """A deterministic, imperfectly separable binary problem (AUC ~0.9)."""
    generator = np.random.default_rng(7)
    y = np.repeat([0, 1], [900, 100])
    scores = np.concatenate(
        [
            generator.beta(2, 8, 900),
            generator.beta(8, 2, 100),
        ]
    )
    return y, np.clip(scores, 0.0, 1.0)


@pytest.fixture(scope="session")
def baseline_record() -> dict:
    """The Phase 1 baseline record, if it has been generated."""
    path: Path = PATHS.baseline_reports / "baseline_metrics.json"
    if not path.exists():
        pytest.skip("run `python scripts/reproduce_baseline.py` first")
    return json.loads(path.read_text(encoding="utf-8"))
