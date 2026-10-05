"""Idempotently seed the runtime registry after Alembic migrations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "src"), str(root)]

from credit_risk.config.paths import PATHS
from database.repository import promote_model, register_model, register_policy, session_scope


def main() -> None:
    calibration = json.loads(
        (PATHS.reports / "calibration" / "calibration.json").read_text(encoding="utf-8")
    )
    policy = json.loads(
        (PATHS.artifacts / "policy" / "policy-v1.json").read_text(encoding="utf-8")
    )
    with session_scope() as session:
        model = register_model(
            session,
            name=calibration["model"],
            version=calibration["artifact"]["sha256"][:12],
            stage="candidate",
            artifact_path=calibration["artifact"]["path"],
            artifact_sha256=calibration["artifact"]["sha256"],
            calibration_method=calibration["selection"]["method"],
            feature_schema_version="gold-v1",
            notes="BCG X portfolio demonstration; simulation only",
        )
        register_policy(
            session,
            version=policy["version"],
            review_threshold=policy["review_threshold"],
            decline_threshold=policy["decline_threshold"],
            bands=policy["bands"],
            cost_matrix=policy["metadata"]["cost_matrix"],
            active=True,
            notes=policy["notes"],
        )
        promote_model(session, model.id, "champion")


if __name__ == "__main__":
    main()
