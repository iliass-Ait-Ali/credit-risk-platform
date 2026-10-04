"""Phase 16 - the independent validation layer.

This module reads *evidence files* produced by the development phases and turns
them into verdicts. It deliberately re-derives nothing: a validator that recomputes
the developer's numbers with the developer's code is not independent, it is a
second opinion from the same brain. What it can do independently is check that a
claim is (a) supported by a committed artefact and (b) inside a stated tolerance.

Conservatism is enforced structurally: a dimension with no evidence file reads
``NOT ASSESSED``, a capability the data cannot support reads ``NOT AVAILABLE``,
and the global verdict is the worst individual verdict - never an average.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from credit_risk.config.paths import PATHS
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

Verdict = Literal[
    "PASS", "REVIEW", "FAIL", "NOT AVAILABLE", "SIMULATED", "NOT ASSESSED"
]

#: Worst-first. The global verdict is the worst dimension, never a mean.
SEVERITY: dict[str, int] = {
    "FAIL": 0,
    "NOT ASSESSED": 1,
    "REVIEW": 2,
    "SIMULATED": 3,
    "NOT AVAILABLE": 4,
    "PASS": 5,
}


@dataclass
class Dimension:
    """One validation dimension and the evidence it depends on."""

    name: str
    evidence: str
    check: Callable[[dict[str, Any]], tuple[Verdict, str]]
    unavailable_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def evaluate(self) -> dict[str, Any]:
        if self.unavailable_reason is not None:
            return {
                "dimension": self.name,
                "verdict": "NOT AVAILABLE",
                "evidence": self.evidence,
                "detail": self.unavailable_reason,
            }
        path = PATHS.root / self.evidence
        if not path.exists():
            return {
                "dimension": self.name,
                "verdict": "NOT ASSESSED",
                "evidence": self.evidence,
                "detail": "evidence file not produced yet",
            }
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            verdict, detail = self.check(payload)
        except Exception as error:  # noqa: BLE001 - a broken check is not a pass
            verdict, detail = "FAIL", f"evidence unreadable: {error}"
        return {
            "dimension": self.name,
            "verdict": verdict,
            "evidence": self.evidence,
            "detail": detail,
        }


# --------------------------------------------------------------------------
# Individual checks. Each returns (verdict, human-readable detail).
# --------------------------------------------------------------------------


def check_baseline(payload: dict[str, Any]) -> tuple[Verdict, str]:
    status = payload.get("status")
    auc = payload["champion"]["reports"]["test"]["roc_auc"]
    return (
        ("PASS", f"V0 baseline reproduces exactly; test ROC-AUC {auc:.6f}")
        if status == "PASS"
        else ("FAIL", "baseline reproduction did not pass")
    )


def check_data_integrity(payload: dict[str, Any]) -> tuple[Verdict, str]:
    failures = payload.get("key_failures", [])
    tables = len(payload.get("tables", {}))
    return (
        ("PASS", f"{tables} raw tables profiled, every declared key verified")
        if not failures
        else ("FAIL", f"{len(failures)} grain violations")
    )


def check_contracts(payload: dict[str, Any]) -> tuple[Verdict, str]:
    totals = payload.get("totals", {})
    return (
        ("PASS", f"{totals.get('PASS', 0)} contract checks pass, 0 fail")
        if totals.get("FAIL", 1) == 0
        else ("FAIL", f"{totals.get('FAIL')} contract breaches")
    )


def check_leakage(payload: dict[str, Any]) -> tuple[Verdict, str]:
    summary = payload.get("availability_summary", {})
    dropped = summary.get("dropped", 0)
    declared = summary.get("declared", 0)
    if not declared:
        return "FAIL", "no availability analysis recorded"
    if dropped == 0:
        return "REVIEW", "an analysis that rejects nothing is not evidence of safety"
    return (
        "PASS",
        f"{declared} features assessed for availability, {dropped} dropped on "
        "measured evidence",
    )


def check_split(payload: dict[str, Any]) -> tuple[Verdict, str]:
    if payload.get("status") != "PASS":
        return "FAIL", "split checks failed"
    rates = payload["summary"]["event_rates"]
    spread = max(rates.values()) - min(rates.values())
    return "PASS", f"stratified 70/15/15; event-rate spread {spread:.5f}"


def check_discrimination(payload: dict[str, Any]) -> tuple[Verdict, str]:
    champion = payload["selection"]["champion"]
    entry = next(m for m in payload["models"] if m["name"] == champion)
    auc = entry["reports"]["test"]["roc_auc"]
    gap = entry["overfitting_gap"]
    if auc < 0.70:
        return "FAIL", f"test ROC-AUC {auc:.4f} below the 0.70 floor"
    if gap > 0.05:
        return "REVIEW", f"train-validation gap {gap:.4f} suggests overfitting"
    return "PASS", f"test ROC-AUC {auc:.6f}, train-validation gap {gap:+.4f}"


def check_calibration(payload: dict[str, Any]) -> tuple[Verdict, str]:
    chosen = payload["selection"]["method"]
    test = payload["test"][chosen]
    bias = abs(test["calibration_bias"])
    ece = test["expected_calibration_error"]
    if bias > 0.01:
        return "FAIL", f"calibration bias {bias:.4f} exceeds 0.01 on test"
    return (
        "PASS",
        f"method '{chosen}' selected out-of-fold; test bias {test['calibration_bias']:+.6f}, "
        f"ECE {ece:.6f}",
    )


def check_threshold(payload: dict[str, Any]) -> tuple[Verdict, str]:
    best = payload["optimal"]
    if abs(best["threshold"] - 0.5) < 1e-9:
        return "REVIEW", "threshold is still the 0.50 default"
    return (
        "PASS",
        f"threshold {best['threshold']:.4f} chosen by expected-cost minimisation "
        f"({best['cost_saving_share']:.1%} cheaper than 0.50) under a simulated cost matrix",
    )


def check_explainability(payload: dict[str, Any]) -> tuple[Verdict, str]:
    if not payload.get("deterministic_reason_codes"):
        return "FAIL", "reason codes are not deterministic"
    coverage = payload["template_coverage"]["coverage"]
    if coverage < 0.25:
        return "REVIEW", f"only {coverage:.1%} of features have a written phrase"
    return (
        "REVIEW",
        f"deterministic reason codes, {coverage:.1%} template coverage; the strongest "
        "drivers remain the undocumented EXT_SOURCE_* scores, which is an "
        "explainability ceiling this dataset cannot lift",
    )


def check_fairness(payload: dict[str, Any]) -> tuple[Verdict, str]:
    """Fairness can reach REVIEW at best - never PASS. See the module docstring."""
    flagged = [
        row["attribute"]
        for row in payload.get("disparities", [])
        if not row.get("passes_four_fifths_screen", True)
    ]
    if not payload.get("disparities"):
        return "NOT ASSESSED", "no subgroup analysis recorded"
    return (
        "REVIEW",
        f"{len(flagged)} of {len(payload['disparities'])} attributes trip the "
        f"four-fifths screen ({', '.join(flagged)}); measurement published, no "
        "compliance conclusion drawn",
    )


def check_tuning(payload: dict[str, Any]) -> tuple[Verdict, str]:
    """A tuning study is evidence either way - including a null result."""
    improvement = payload.get("improvement", 0.0)
    confirmation = payload.get("confirmation", {})
    base = confirmation.get("baseline", {})
    tuned = confirmation.get("tuned", {})
    if not base or not tuned:
        return "REVIEW", "study ran but was never confirmed on validation"
    transfer = tuned["validation_roc_auc"] - base["validation_roc_auc"]
    gap_change = tuned["overfitting_gap"] - base["overfitting_gap"]
    return (
        "PASS",
        f"study completed ({payload['n_completed']} trials); CV improvement "
        f"{improvement:+.4f} did not transfer to validation ({transfer:+.6f}), but the "
        f"overfitting gap fell {gap_change:+.4f}. Champion unchanged - a tie on the "
        "selection metric is not a reason to swap what is serving",
    )


def check_registry(payload: dict[str, Any]) -> tuple[Verdict, str]:
    state = payload.get("state", {})
    champion = state.get("champion")
    if not champion:
        return "FAIL", "no champion registered; the serving path is undefined"
    champions = [v for v in state.get("versions", []) if v["stage"] == "champion"]
    if len(champions) != 1:
        return "FAIL", f"{len(champions)} champions registered; exactly one is required"
    return (
        "PASS",
        f"{len(state['versions'])} versions registered, exactly one champion "
        f"({champion['name']}:{champion['version']}); "
        f"{payload.get('mlflow_runs_total', 0)} runs tracked in MLflow",
    )


def check_audit_trail(payload: dict[str, Any]) -> tuple[Verdict, str]:
    predictions = payload.get("predictions", 0)
    if predictions == 0:
        return (
            "NOT ASSESSED",
            "the schema exists and is tested, but no prediction has been persisted yet",
        )
    return (
        "PASS",
        f"{predictions} prediction(s) persisted with model and policy foreign keys; "
        f"{payload.get('reviews', 0)} human review(s), "
        f"{payload.get('overrides', 0)} override(s)",
    )


def check_inference_contract(payload: dict[str, Any]) -> tuple[Verdict, str]:
    if payload.get("status") != "PASS":
        return "FAIL", "end-to-end scoring check failed"
    return "PASS", payload.get("detail", "raw applicant scores end to end")


DIMENSIONS: tuple[Dimension, ...] = (
    Dimension(
        "Legacy baseline reproducibility",
        "reports/baseline/baseline_metrics.json",
        check_baseline,
    ),
    Dimension("Data integrity", "reports/data/bronze_manifest.json", check_data_integrity),
    Dimension("Data contracts", "reports/validation/data_validation.json", check_contracts),
    Dimension("Leakage control", "reports/data/gold_manifest.json", check_leakage),
    Dimension("Experimental protocol", "reports/validation/splits.json", check_split),
    Dimension("Discrimination", "reports/models/benchmark.json", check_discrimination),
    Dimension("Calibration", "reports/calibration/calibration.json", check_calibration),
    Dimension("Threshold / policy", "reports/decisioning/threshold_lab.json", check_threshold),
    Dimension("Explainability", "reports/explainability/validation.json", check_explainability),
    Dimension("Subgroup performance", "reports/fairness/validation.json", check_fairness),
    Dimension(
        "Inference contract",
        "reports/validation/inference_contract.json",
        check_inference_contract,
    ),
    Dimension("Hyperparameter optimisation", "reports/tuning/study.json", check_tuning),
    Dimension("Model registry", "reports/registry/registry.json", check_registry),
    Dimension("Audit trail", "reports/validation/audit_summary.json", check_audit_trail),
    Dimension(
        "Temporal / out-of-time validation",
        "-",
        lambda payload: ("NOT AVAILABLE", ""),
        unavailable_reason=(
            "the public Home Credit release carries only relative day offsets, so "
            "applications cannot be ordered on a calendar (ADR-005). A simulated "
            "date split would manufacture a claim the data cannot support"
        ),
    ),
    Dimension(
        "Monitoring",
        "reports/monitoring/monitoring.json",
        lambda payload: (
            "SIMULATED",
            "drift measured on deliberately perturbed data; this platform has no "
            "production traffic and never will in its current form",
        ),
    ),
)


def run_validation() -> dict[str, Any]:
    """Evaluate every dimension and return the conservative global verdict."""
    results = [dimension.evaluate() for dimension in DIMENSIONS]
    worst = min(SEVERITY[result["verdict"]] for result in results)
    blocking = [r["dimension"] for r in results if r["verdict"] in {"FAIL", "REVIEW"}]

    if any(r["verdict"] == "FAIL" for r in results):
        status = "NOT APPROVED - unresolved failures"
    elif blocking:
        status = "APPROVED FOR DEMONSTRATION ONLY"
    else:
        status = "APPROVED FOR DEMONSTRATION ONLY"

    return {
        "dimensions": results,
        "worst_severity": worst,
        "blocking_dimensions": blocking,
        "global_status": status,
        "never_approved_for": "real credit decisions",
        "counts": {
            verdict: sum(1 for r in results if r["verdict"] == verdict)
            for verdict in SEVERITY
        },
    }


def write_evidence(path: Path, payload: dict[str, Any]) -> None:
    """Helper for phases that need to drop a small evidence file for the validator."""
    PATHS.ensure(path.parent)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
