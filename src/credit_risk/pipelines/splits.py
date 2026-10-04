"""Phase 5 - the one canonical dataset split.

The split is materialised as an *assignment table* (``SK_ID_CURR`` -> split
label), not as three copies of the feature matrix. That makes it cheap, makes it
hashable, and makes it impossible for train and test to drift apart in content:
they are always views over the same gold table.

The final test set is never touched during model selection. There is no
out-of-time split, because the dataset cannot support one (ADR-005).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from credit_risk.config.paths import PATHS
from credit_risk.config.settings import ExperimentConfig
from credit_risk.utils.hashing import file_digest
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

SPLIT_NAMES = ("train", "validation", "test")
ID_COLUMN = "SK_ID_CURR"
SPLIT_COLUMN = "split"


def splits_path() -> Path:
    return PATHS.gold / "splits.parquet"


@dataclass(frozen=True)
class SplitAssignment:
    """Applicant-to-split assignment plus its provenance."""

    frame: pd.DataFrame
    seed: int
    sha256: str = ""

    def ids(self, split: str) -> np.ndarray:
        if split not in SPLIT_NAMES:
            raise ValueError(f"unknown split {split!r}; expected one of {SPLIT_NAMES}")
        return self.frame.loc[self.frame[SPLIT_COLUMN] == split, ID_COLUMN].to_numpy()

    def sizes(self) -> dict[str, int]:
        counts = self.frame[SPLIT_COLUMN].value_counts()
        return {name: int(counts.get(name, 0)) for name in SPLIT_NAMES}

    def event_rates(self, target: pd.Series) -> dict[str, float]:
        joined = self.frame.set_index(ID_COLUMN)[SPLIT_COLUMN]
        aligned = target.reindex(joined.index)
        return {
            name: float(aligned[joined == name].mean()) for name in SPLIT_NAMES
        }


def assign_splits(
    ids: np.ndarray, target: np.ndarray, config: ExperimentConfig
) -> pd.DataFrame:
    """Stratified three-way assignment, deterministic for a fixed seed.

    Implemented directly rather than via two nested ``train_test_split`` calls so
    that the proportions are exact and the code says what it does.
    """
    if len(ids) != len(target):
        raise ValueError("ids and target must have the same length")
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("ids must be unique")

    rng = np.random.default_rng(config.random_seed)
    assignment = np.empty(len(ids), dtype=object)

    for label in np.unique(target):
        positions = np.flatnonzero(target == label)
        shuffled = rng.permutation(positions)
        n = len(shuffled)
        n_train = int(round(n * config.split.train))
        n_validation = int(round(n * config.split.validation))
        assignment[shuffled[:n_train]] = "train"
        assignment[shuffled[n_train : n_train + n_validation]] = "validation"
        assignment[shuffled[n_train + n_validation :]] = "test"

    return pd.DataFrame({ID_COLUMN: ids, SPLIT_COLUMN: assignment})


def build_splits(
    gold: pd.DataFrame, config: ExperimentConfig, *, persist: bool = True
) -> SplitAssignment:
    """Create (and optionally persist) the canonical split from the gold table."""
    if ID_COLUMN not in gold.columns or config.target not in gold.columns:
        raise ValueError(f"gold table must carry {ID_COLUMN} and {config.target}")

    frame = assign_splits(
        gold[ID_COLUMN].to_numpy(),
        gold[config.target].to_numpy(),
        config,
    )
    digest = ""
    if persist:
        PATHS.ensure(PATHS.gold)
        frame.to_parquet(splits_path(), index=False)
        digest = file_digest(splits_path())
        logger.info("wrote %s (%s)", splits_path(), digest[:16])
    return SplitAssignment(frame=frame, seed=config.random_seed, sha256=digest)


def load_splits() -> SplitAssignment:
    """Load the persisted split assignment."""
    path = splits_path()
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found - run `python scripts/build_splits.py` first"
        )
    return SplitAssignment(
        frame=pd.read_parquet(path),
        seed=0,
        sha256=file_digest(path),
    )


def split_frames(
    gold: pd.DataFrame, assignment: SplitAssignment, target: str = "TARGET"
) -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    """Materialise (X, y) per split as views over one gold table."""
    merged = gold.merge(assignment.frame, on=ID_COLUMN, how="inner", validate="1:1")
    result: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
    for name in SPLIT_NAMES:
        part = merged[merged[SPLIT_COLUMN] == name]
        y = part[target].to_numpy(dtype=int)
        X = part.drop(columns=[target, SPLIT_COLUMN])
        result[name] = (X.reset_index(drop=True), y)
    return result


def describe(assignment: SplitAssignment, target: pd.Series) -> dict[str, Any]:
    """Summary suitable for a manifest."""
    sizes = assignment.sizes()
    total = sum(sizes.values())
    return {
        "seed": assignment.seed,
        "sha256": assignment.sha256,
        "sizes": sizes,
        "shares": {name: round(size / total, 6) for name, size in sizes.items()},
        "event_rates": assignment.event_rates(target),
        "total": total,
        "temporal_split": "NOT AVAILABLE - dataset carries no absolute dates (ADR-005)",
    }
