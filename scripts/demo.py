"""Phase 35 - deterministic demo mode.

Scores a fixed, seeded sample of applicants end to end and prints the result, so
that someone with a fresh clone can see the platform work in one command without
touching a database, a container or a browser.

    python scripts/demo.py          # 10 applicants
    python scripts/demo.py -n 25

Every applicant shown is a **real row from the public Home Credit test split**,
not a synthetic person and not a customer. Every decision shown is simulated.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import pandas as pd

from credit_risk.config.paths import PATHS
from credit_risk.features.gold import gold_path
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

BANNER = """
================================================================================
  CREDIT RISK DECISION INTELLIGENCE PLATFORM - DEMO
================================================================================
  Public Home Credit data. Not connected to any lender.
  Every decision below is SIMULATED and must not be used for any real
  credit decision. The score is a probability of early payment difficulty,
  not a Basel probability of default.
================================================================================
"""

REQUIRED = (
    ("data/gold/application_features.parquet", "make features"),
    ("reports/calibration/calibration.json", "make calibrate"),
    ("reports/decisioning/threshold_lab.json", "make threshold"),
)


def preflight() -> str | None:
    for relative, command in REQUIRED:
        if not (PATHS.root / relative).exists():
            return f"missing {relative} - run `{command}` (or `make pipeline`)"
    return None


def run(n: int) -> dict[str, Any]:
    calibration = json.loads(
        (PATHS.reports / "calibration" / "calibration.json").read_text(encoding="utf-8")
    )
    threshold = json.loads(
        (PATHS.reports / "decisioning" / "threshold_lab.json").read_text(encoding="utf-8")
    )
    model = joblib.load(PATHS.root / calibration["artifact"]["path"])
    policy = threshold["policy"]

    frame = pd.read_parquet(gold_path())
    rng = np.random.default_rng(42)  # fixed: the demo is the same every time
    index = rng.choice(len(frame), size=min(n, len(frame)), replace=False)
    sample = frame.iloc[np.sort(index)].reset_index(drop=True)
    features = sample.drop(columns=["TARGET"])

    risk = model.predict_risk(features)
    bands, actions = [], []
    for value in risk:
        band = next(b for b in policy["bands"] if value < b["upper_exclusive"])
        bands.append(band["band"])
        actions.append(band["action"])

    result = pd.DataFrame(
        {
            "SK_ID_CURR": sample["SK_ID_CURR"],
            "risk": risk,
            "band": bands,
            "simulated_decision": actions,
            "actual_outcome": np.where(sample["TARGET"] == 1, "difficulty", "repaid"),
        }
    )
    return {
        "model": calibration["model"],
        "calibration": calibration["selection"]["method"],
        "policy": policy["version"],
        "review_threshold": policy["review_threshold"],
        "decline_threshold": policy["decline_threshold"],
        "result": result,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", type=int, default=10, help="applicants to score")
    args = parser.parse_args()

    print(BANNER)
    problem = preflight()
    if problem:
        print(f"  Cannot run the demo: {problem}\n")
        return 1

    record = run(args.n)
    result = record["result"]

    print(
        f"  Model      : {record['model']} "
        f"(calibration: {record['calibration']})\n"
        f"  Policy     : {record['policy']} "
        f"(review >= {record['review_threshold']:.4f}, "
        f"decline >= {record['decline_threshold']:.4f})\n"
    )
    print(f"  {'APPLICANT':>10}  {'RISK':>8}  {'BAND':<10} {'SIMULATED':<15} {'ACTUAL':<12}")
    print("  " + "-" * 62)
    for _, row in result.iterrows():
        print(
            f"  {int(row['SK_ID_CURR']):>10}  {row['risk']:>7.2%}  "
            f"{row['band']:<10} {row['simulated_decision']:<15} {row['actual_outcome']:<12}"
        )

    counts = result["simulated_decision"].value_counts()
    print("\n  Simulated decision mix:")
    for action in ("ACCEPT", "MANUAL_REVIEW", "DECLINE"):
        print(f"    {action:<15} {int(counts.get(action, 0)):>3}")

    flagged = result[result["risk"] >= record["review_threshold"]]
    caught = int((flagged["actual_outcome"] == "difficulty").sum())
    total = int((result["actual_outcome"] == "difficulty").sum())
    print(
        f"\n  Of {total} applicant(s) who did have payment difficulty, "
        f"{caught} were flagged at the policy threshold."
    )
    print(
        "\n  The 'actual outcome' column exists only because this is a historical\n"
        "  dataset with known labels. In production it would not be available at\n"
        "  scoring time - which is exactly why the threshold was chosen on a\n"
        "  held-out split rather than on the applicants being scored.\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
