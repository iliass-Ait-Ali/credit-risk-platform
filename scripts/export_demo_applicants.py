"""Build schema-valid synthetic demo applicants from independently sampled columns.

No source row is preserved: every feature is sampled independently with a fixed
seed, identifiers are newly assigned, and the output is labelled simulation-only.
The resulting bundle is small enough to ship with the runtime image.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))

from credit_risk.config.paths import PATHS
from credit_risk.features.gold import gold_path


def scalar(value: object) -> object:
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def run(count: int = 3) -> Path:
    source = gold_path()
    if not source.exists():
        raise FileNotFoundError(
            "gold features are required once to export the portable demo bundle; "
            "run the full-data pipeline first"
        )
    frame = pd.read_parquet(source).drop(columns=["TARGET"], errors="ignore")
    rng = np.random.default_rng(20260819)
    applicants = []
    for position in range(count):
        features = {
            column: scalar(frame[column].iloc[int(rng.integers(0, len(frame)))])
            for column in frame.columns
        }
        features["SK_ID_CURR"] = 9_900_001 + position
        applicants.append(
            {
                "id": f"synthetic-{position + 1}",
                "label": f"Synthetic demonstration applicant {position + 1}",
                "features": features,
            }
        )
    payload = {
        "schema_version": "gold-v1",
        "scope": "SIMULATION ONLY - never a real applicant",
        "generation": "fixed-seed independent per-column sampling; no source row retained",
        "applicants": applicants,
    }
    destination = PATHS.data / "demo" / "synthetic_applicants.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return destination


if __name__ == "__main__":
    print(run())
