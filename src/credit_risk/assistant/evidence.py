"""Phase 27 - the evidence layer under the GenAI analyst.

The assistant never reasons from memory. Every question is first answered by
*retrieval*: a deterministic lookup against the committed evidence files, which
returns typed facts with the file each one came from. Only then is a language
model allowed to phrase those facts.

This ordering is the entire safety design:

- if retrieval finds nothing, the answer is "unavailable" - there is no fallback
  to the model's own knowledge;
- the model receives facts and citations, never the raw dataset and never an
  applicant's record;
- the model is told, and the system enforces, that it may not produce a lending
  decision.

Everything in this module works with no API key and no network. The language
model is a *presentation* layer over it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from credit_risk.config.paths import PATHS
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class Fact:
    """One retrieved fact and the file that proves it."""

    key: str
    value: Any
    source: str
    note: str = ""

    def render(self) -> str:
        value = self.value
        if isinstance(value, float):
            value = f"{value:.6f}"
        line = f"- {self.key}: {value}  [source: {self.source}]"
        return f"{line}\n  ({self.note})" if self.note else line

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "value": self.value, "source": self.source, "note": self.note}


def _read(relative: str) -> dict[str, Any]:
    path = PATHS.root / relative
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# --------------------------------------------------------------------------
# Topic retrievers. Each returns [] when its evidence file is absent, which is
# what makes "unavailable" a real answer rather than a polite refusal.
# --------------------------------------------------------------------------


def performance_facts() -> list[Fact]:
    benchmark = _read("reports/models/benchmark.json")
    if not benchmark:
        return []
    champion = benchmark["selection"]["champion"]
    entry = next(m for m in benchmark["models"] if m["name"] == champion)
    source = "reports/models/benchmark.json"
    facts = [
        Fact("champion model", champion, source),
        Fact("test ROC-AUC", entry["reports"]["test"]["roc_auc"], source),
        Fact("validation ROC-AUC", entry["reports"]["validation"]["roc_auc"], source),
        Fact("test PR-AUC", entry["reports"]["test"]["pr_auc"], source),
        Fact("test Brier", entry["reports"]["test"]["brier"], source),
        Fact("test KS", entry["reports"]["test"]["ks"], source),
        Fact(
            "train-validation gap",
            entry["overfitting_gap"],
            source,
            "flagged REVIEW by the independent validator",
        ),
        Fact("selection rule", benchmark["selection"]["rule"], source),
    ]
    baseline = _read("reports/baseline/baseline_metrics.json")
    if baseline:
        facts.append(
            Fact(
                "legacy V0 test ROC-AUC",
                baseline["champion"]["reports"]["test"]["roc_auc"],
                "reports/baseline/baseline_metrics.json",
            )
        )
    return facts


def calibration_facts() -> list[Fact]:
    record = _read("reports/calibration/calibration.json")
    if not record:
        return []
    method = record["selection"]["method"]
    source = "reports/calibration/calibration.json"
    facts = [
        Fact("selected calibration method", method, source, "chosen out-of-fold"),
        Fact("test calibration bias", record["test"][method]["calibration_bias"], source),
        Fact(
            "test expected calibration error",
            record["test"][method]["expected_calibration_error"],
            source,
        ),
    ]
    for candidate in ("identity", "sigmoid", "isotonic"):
        if candidate in record["test"]:
            facts.append(
                Fact(
                    f"{candidate} test log-loss", record["test"][candidate]["log_loss"], source
                )
            )
    if "validation_in_sample" in record:
        facts.append(
            Fact(
                "isotonic in-sample ECE",
                record["validation_in_sample"]["isotonic"]["expected_calibration_error"],
                source,
                "perfect in-sample and worst on test; why selection is out-of-fold",
            )
        )
    return facts


def threshold_facts() -> list[Fact]:
    record = _read("reports/decisioning/threshold_lab.json")
    if not record:
        return []
    source = "reports/decisioning/threshold_lab.json"
    best = record["optimal"]
    return [
        Fact("review threshold", record["policy"]["review_threshold"], source),
        Fact("decline threshold", record["policy"]["decline_threshold"], source),
        Fact("recall at threshold", best["recall"], source),
        Fact("flag rate at threshold", best["flag_rate"], source),
        Fact(
            "cost saving vs 0.50",
            best["cost_saving_share"],
            source,
            "under an invented, configurable cost matrix",
        ),
        Fact("assumed FN:FP cost ratio", record["costs"]["ratio_fn_to_fp"], source),
    ]


def fairness_facts() -> list[Fact]:
    record = _read("reports/fairness/validation.json")
    if not record:
        return []
    source = "reports/fairness/validation.json"
    facts = [Fact("policy threshold used", record["threshold"], source)]
    for row in record["disparities"]:
        facts.append(
            Fact(
                f"{row['attribute']} four-fifths ratio",
                row["four_fifths_ratio"],
                source,
                "screen passed" if row["passes_four_fifths_screen"] else "SCREEN FLAGGED",
            )
        )
    return facts


def drift_facts() -> list[Fact]:
    record = _read("reports/monitoring/monitoring.json")
    if not record:
        return []
    source = "reports/monitoring/monitoring.json"
    held_out = record["held_out_evaluation"]
    facts = [
        Fact("held-out score PSI", held_out["score_drift"]["psi"], source),
        Fact("schema intact", held_out["data_quality"]["schema_intact"], source),
        Fact(
            "all simulated perturbations detected",
            record["all_perturbations_detected"],
            source,
            record["label"],
        ),
    ]
    for entry in record["drift_simulations"]:
        facts.append(
            Fact(
                f"simulation '{entry['name']}' max numeric PSI",
                entry["max_feature_psi"],
                source,
                entry["description"],
            )
        )
    return facts


def validation_facts() -> list[Fact]:
    record = _read("validation_reports/validation.json")
    if not record:
        return []
    source = "validation_reports/validation.json"
    facts = [Fact("global status", record["global_status"], source)]
    for row in record["dimensions"]:
        facts.append(Fact(row["dimension"], row["verdict"], source, row["detail"]))
    return facts


def data_facts() -> list[Fact]:
    bronze = _read("reports/data/bronze_manifest.json")
    gold = _read("reports/data/gold_manifest.json")
    facts: list[Fact] = []
    if bronze:
        source = "reports/data/bronze_manifest.json"
        facts += [
            Fact("raw tables", len(bronze["tables"]), source),
            Fact("raw rows", bronze["totals"]["rows"], source),
        ]
    if gold:
        source = "reports/data/gold_manifest.json"
        facts += [
            Fact("modelling rows", gold["modelling"]["rows"], source),
            Fact("gold columns", gold["modelling"]["columns"], source),
            Fact("event rate", gold["modelling"]["event_rate"], source),
            Fact(
                "features dropped on availability grounds",
                gold["availability_summary"]["dropped"],
                source,
            ),
        ]
    return facts


def registry_facts() -> list[Fact]:
    record = _read("reports/registry/registry.json")
    if not record:
        return []
    source = "reports/registry/registry.json"
    champion = record["state"].get("champion") or {}
    return [
        Fact("registered champion", champion.get("name"), source),
        Fact("champion version", champion.get("version"), source),
        Fact("registered versions", len(record["state"].get("versions", [])), source),
        Fact("MLflow runs tracked", record["mlflow_runs_total"], source),
    ]


def explainability_facts() -> list[Fact]:
    record = _read("reports/explainability/validation.json")
    importance_path = PATHS.reports / "explainability" / "global_importance.csv"
    facts: list[Fact] = []
    if record:
        source = "reports/explainability/validation.json"
        facts += [
            Fact(
                "reason codes deterministic",
                record["deterministic_reason_codes"],
                source,
            ),
            Fact(
                "reason template coverage",
                record["template_coverage"]["coverage"],
                source,
            ),
        ]
    if importance_path.exists():
        import pandas as pd

        top = pd.read_csv(importance_path).head(5)
        for _, row in top.iterrows():
            facts.append(
                Fact(
                    f"top driver: {row['feature']}",
                    row["mean_abs_shap"],
                    "reports/explainability/global_importance.csv",
                    "mean |SHAP|",
                )
            )
    return facts


TOPICS: dict[str, Any] = {
    "performance": performance_facts,
    "calibration": calibration_facts,
    "threshold": threshold_facts,
    "fairness": fairness_facts,
    "drift": drift_facts,
    "validation": validation_facts,
    "data": data_facts,
    "registry": registry_facts,
    "explainability": explainability_facts,
}

#: Keyword -> topic. Deliberately a lookup table rather than an embedding
#: search: the routing must be inspectable and identical every time, and there
#: are nine topics, not nine thousand documents.
KEYWORDS: dict[str, tuple[str, ...]] = {
    "performance": ("auc", "performance", "accurate", "roc", "brier", "ks", "compare model",
                    "champion", "better", "improve", "gain", "v0", "legacy", "baseline"),
    "calibration": ("calibrat", "probability", "isotonic", "platt", "sigmoid", "log-loss",
                    "logloss", "ece"),
    "threshold": ("threshold", "cut-off", "cutoff", "decision", "policy", "cost", "approve",
                  "decline", "accept", "recall at"),
    "fairness": ("fair", "bias", "discriminat", "gender", "age band", "subgroup", "protected",
                 "four-fifths", "disparate"),
    "drift": ("drift", "monitor", "psi", "stability", "perturbation", "shift"),
    "validation": ("validat", "verdict", "approved", "governance", "sign-off", "signoff",
                   "audit", "status"),
    "data": ("data", "feature", "rows", "tables", "leakage", "availability", "dataset",
             "missing"),
    "registry": ("registry", "version", "mlflow", "lineage", "artefact", "artifact",
                 "deployed", "serving"),
    # "driv" matches both "drives" and "driver"; a question can legitimately
    # route to several topics, and keeping both beats guessing which one the
    # asker meant.
    "explainability": ("explain", "shap", "reason", "driv", "why", "interpret",
                       "importance", "contribut"),
}


def route(question: str) -> list[str]:
    """Pick topics by keyword. Ties are kept - a question can span topics."""
    lowered = question.lower()
    hits = [topic for topic, words in KEYWORDS.items() if any(w in lowered for w in words)]
    return hits or []


def retrieve(question: str) -> tuple[list[str], list[Fact]]:
    """Return the routed topics and every fact they yield."""
    topics = route(question)
    facts: list[Fact] = []
    for topic in topics:
        facts.extend(TOPICS[topic]())
    return topics, facts
