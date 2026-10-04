"""Canonical filesystem layout.

Every path in the platform is derived from :data:`PATHS`. No module is allowed
to hard-code an absolute path (a documented defect of the V0 codebase).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_ENV_ROOT = "CREDIT_RISK_ROOT"


def _detect_root() -> Path:
    """Return the repository root.

    Resolution order: ``$CREDIT_RISK_ROOT`` then the third parent of this file
    (``src/credit_risk/config/paths.py`` -> repository root).
    """
    env = os.environ.get(_ENV_ROOT)
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Paths:
    """Immutable view of the project directory layout."""

    root: Path

    # --- data zones -------------------------------------------------------
    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def raw(self) -> Path:
        return self.data / "raw" / "home-credit-default-risk"

    @property
    def bronze(self) -> Path:
        return self.data / "bronze"

    @property
    def silver(self) -> Path:
        return self.data / "silver"

    @property
    def gold(self) -> Path:
        return self.data / "gold"

    # --- legacy V0 artefacts (read-only) ----------------------------------
    @property
    def legacy_processed(self) -> Path:
        return self.data / "processed"

    @property
    def legacy_features(self) -> Path:
        return self.data / "features"

    @property
    def legacy_models(self) -> Path:
        return self.root / "models"

    # --- outputs ----------------------------------------------------------
    @property
    def configs(self) -> Path:
        return self.root / "configs"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def baseline_reports(self) -> Path:
        return self.reports / "baseline"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    def raw_table(self, name: str) -> Path:
        """Path of a raw Kaggle table, e.g. ``raw_table("bureau")``."""
        return self.raw / f"{name}.csv"

    def ensure(self, *paths: Path) -> None:
        """Create the given directories if they do not exist."""
        for path in paths:
            path.mkdir(parents=True, exist_ok=True)


PATHS = Paths(root=_detect_root())
