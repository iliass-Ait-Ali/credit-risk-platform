"""Read-only access to the frozen Legacy V0 artefacts.

The V0 pipeline lived inside notebooks and left behind CSV splits under
``data/processed/`` and joblib estimators under ``models/``. Nothing in this
module writes to those locations: the legacy evidence is immutable input to the
baseline reproduction (Phase 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from credit_risk.config.paths import PATHS
from credit_risk.utils.hashing import file_digest
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

LEGACY_SPLIT_FILES: dict[str, str] = {
    "X_train": "X_train_scaled.csv",
    "y_train": "y_train.csv",
    "X_val": "X_val_scaled.csv",
    "y_val": "y_val.csv",
    "X_test": "X_test_scaled.csv",
    "y_test": "y_test.csv",
}

# The V0 model that GUIDE_INSTALLATION.md reports as the selected champion.
LEGACY_CHAMPION = "best_model.joblib"


@dataclass(frozen=True)
class LegacySplits:
    """The V0 train/validation/test matrices plus provenance digests."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    digests: dict[str, str]

    @property
    def feature_names(self) -> list[str]:
        return list(self.X_train.columns)

    def sizes(self) -> dict[str, int]:
        return {
            "train": len(self.X_train),
            "validation": len(self.X_val),
            "test": len(self.X_test),
        }

    def event_rates(self) -> dict[str, float]:
        return {
            "train": float(self.y_train.mean()),
            "validation": float(self.y_val.mean()),
            "test": float(self.y_test.mean()),
        }


def _read_target(path: Path) -> np.ndarray:
    frame = pd.read_csv(path)
    if frame.shape[1] != 1:
        raise ValueError(f"{path.name}: expected a single target column, got {frame.shape[1]}")
    return frame.iloc[:, 0].to_numpy(dtype=int)


def load_legacy_splits(directory: Path | None = None, with_digests: bool = True) -> LegacySplits:
    """Load the frozen V0 splits from ``data/processed``.

    Raises ``FileNotFoundError`` with the full list of missing artefacts rather
    than failing one file at a time.
    """
    base = directory or PATHS.legacy_processed
    missing = [name for name in LEGACY_SPLIT_FILES.values() if not (base / name).exists()]
    if missing:
        raise FileNotFoundError(f"missing legacy split artefacts in {base}: {missing}")

    digests: dict[str, str] = {}
    if with_digests:
        for key, name in LEGACY_SPLIT_FILES.items():
            digests[key] = file_digest(base / name)
            logger.info("hashed legacy artefact %s", name)

    frames = {
        key: pd.read_csv(base / name)
        for key, name in LEGACY_SPLIT_FILES.items()
        if key.startswith("X")
    }
    targets = {
        key: _read_target(base / name)
        for key, name in LEGACY_SPLIT_FILES.items()
        if key.startswith("y")
    }

    columns = list(frames["X_train"].columns)
    for key, frame in frames.items():
        if list(frame.columns) != columns:
            raise ValueError(f"{key} column order diverges from X_train")
        if len(frame) != len(targets[key.replace("X", "y")]):
            raise ValueError(f"{key} row count does not match its target vector")

    return LegacySplits(
        X_train=frames["X_train"],
        y_train=targets["y_train"],
        X_val=frames["X_val"],
        y_val=targets["y_val"],
        X_test=frames["X_test"],
        y_test=targets["y_test"],
        digests=digests,
    )


def load_legacy_model(filename: str = LEGACY_CHAMPION) -> tuple[Any, dict[str, Any]]:
    """Load a V0 estimator and return it with its provenance record."""
    path = PATHS.legacy_models / filename
    if not path.exists():
        raise FileNotFoundError(f"legacy model not found: {path}")
    model = joblib.load(path)
    provenance = {
        "file": filename,
        "sha256": file_digest(path),
        "size_bytes": path.stat().st_size,
        "class": f"{type(model).__module__}.{type(model).__name__}",
        "n_features_in": int(getattr(model, "n_features_in_", 0)) or None,
    }
    return model, provenance


def raw_table_profile(name: str, chunksize: int = 500_000) -> dict[str, Any]:
    """Row/column counts for a raw Kaggle table, read in chunks.

    Used by the data inventory; the larger tables do not fit comfortably in
    memory alongside a model, so only counts and dtypes are materialised.
    """
    path = PATHS.raw_table(name)
    if not path.exists():
        raise FileNotFoundError(f"raw table not found: {path}")
    rows = 0
    columns: list[str] = []
    dtypes: dict[str, str] = {}
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        if not columns:
            columns = list(chunk.columns)
            dtypes = {column: str(dtype) for column, dtype in chunk.dtypes.items()}
        rows += len(chunk)
    return {
        "table": name,
        "path": str(path),
        "rows": rows,
        "columns": len(columns),
        "column_names": columns,
        "dtypes": dtypes,
        "size_bytes": path.stat().st_size,
    }
