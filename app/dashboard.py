"""Phase 20 - the credit-risk dashboard.

This is a **view**, not a model. It holds no ML logic: every number on every
screen is read from a committed evidence file or fetched from the API. That
separation is the point - a dashboard that recomputes its own metrics is a
second implementation waiting to disagree with the first.

    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_root / "src"))
    sys.path.insert(0, str(_root))

import pandas as pd
import streamlit as st

from credit_risk.config.paths import PATHS

st.set_page_config(
    page_title="Credit Risk Decision Intelligence",
    page_icon="•",
    layout="wide",
)

BANNER = (
    "**Demonstration platform.** Trained on the public Home Credit dataset. "
    "Not connected to any lender; every decision shown is *simulated* and must "
    "not be used for any real credit decision."
)


@st.cache_data(show_spinner=False)
def load_json(relative: str) -> dict[str, Any]:
    path = PATHS.root / relative
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_csv(relative: str) -> pd.DataFrame:
    path = PATHS.root / relative
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_markdown(relative: str) -> str:
    path = PATHS.root / relative
    return path.read_text(encoding="utf-8") if path.exists() else ""


def missing(what: str, command: str) -> None:
    st.warning(f"{what} not available. Run `{command}` to generate it.")


def screen_overview() -> None:
    st.header("Executive overview")
    benchmark = load_json("reports/models/benchmark.json")
    calibration = load_json("reports/calibration/calibration.json")
    threshold = load_json("reports/decisioning/threshold_lab.json")
    validation = load_json("validation_reports/validation.json")
    baseline = load_json("reports/baseline/baseline_metrics.json")

    if not benchmark:
        missing("Benchmark", "make pipeline")
        return

    champion = benchmark["selection"]["champion"]
    entry = next(m for m in benchmark["models"] if m["name"] == champion)
    test = entry["reports"]["test"]

    columns = st.columns(5)
    columns[0].metric("Champion", champion)
    columns[1].metric("Test ROC-AUC", f"{test['roc_auc']:.4f}")
    if baseline:
        v0 = baseline["champion"]["reports"]["test"]["roc_auc"]
        columns[2].metric("vs Legacy V0", f"{v0:.4f}", f"{test['roc_auc'] - v0:+.4f}")
    if calibration:
        method = calibration["selection"]["method"]
        bias = calibration["test"][method]["calibration_bias"]
        columns[3].metric("Calibration bias", f"{bias:+.5f}", method)
    if threshold:
        columns[4].metric(
            "Review threshold", f"{threshold['policy']['review_threshold']:.4f}"
        )

    if threshold:
        st.subheader("Simulated decision mix")
        rates = threshold["action_rates"]["test"]
        st.dataframe(
            pd.DataFrame(
                [{"action": k, "share of applicants": v} for k, v in rates.items()]
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "SIMULATED policy outcomes on the held-out split. The dataset contains no "
            "lender underwriting policy, so these are not real approval rates."
        )

    if validation:
        st.subheader("Validation status")
        st.code(validation["global_status"] + "\nNOT APPROVED FOR REAL CREDIT DECISIONS")
        st.dataframe(
            pd.DataFrame(validation["dimensions"])[["dimension", "verdict", "detail"]],
            hide_index=True,
            use_container_width=True,
        )


def screen_scoring() -> None:
    st.header("Applicant scoring")
    st.caption(
        "Scores through the persisted artefact - the same code path the API uses. "
        "No model is constructed in this dashboard."
    )
    gold = PATHS.gold / "application_features.parquet"
    calibration = load_json("reports/calibration/calibration.json")
    if not gold.exists() or not calibration:
        missing("Model artefacts", "make pipeline")
        return

    import joblib

    frame = pd.read_parquet(gold).head(500)
    model = joblib.load(PATHS.root / calibration["artifact"]["path"])
    threshold = load_json("reports/decisioning/threshold_lab.json")

    identifier = st.selectbox("Applicant", frame["SK_ID_CURR"].tolist())
    row = frame[frame["SK_ID_CURR"] == identifier].drop(columns=["TARGET"])
    risk = float(model.predict_risk(row)[0])

    columns = st.columns(3)
    columns[0].metric("Probability of payment difficulty", f"{risk:.4%}")
    if threshold:
        policy = threshold["policy"]
        band = next(
            b["band"] for b in policy["bands"] if risk < b["upper_exclusive"]
        )
        action = next(
            b["action"] for b in policy["bands"] if risk < b["upper_exclusive"]
        )
        columns[1].metric("Risk band", band)
        columns[2].metric("Simulated decision", action)
    st.caption(
        "'Probability of payment difficulty' is deliberate wording: the label is an "
        "early-instalment lateness flag, not a Basel default."
    )

    with st.expander("Applicant attributes"):
        display = row.T.reset_index()
        display.columns = ["feature", "value"]
        st.dataframe(display, hide_index=True, use_container_width=True, height=400)


def screen_models() -> None:
    st.header("Model comparison")
    benchmark = load_json("reports/models/benchmark.json")
    if not benchmark:
        missing("Benchmark", "make train")
        return

    rows = [
        {
            "model": m["name"],
            "val ROC-AUC": m["reports"]["validation"]["roc_auc"],
            "test ROC-AUC": m["reports"]["test"]["roc_auc"],
            "PR-AUC": m["reports"]["test"]["pr_auc"],
            "Brier": m["reports"]["test"]["brier"],
            "KS": m["reports"]["test"]["ks"],
            "fit (s)": m["fit_seconds"],
            "artefact (MB)": round(m["artifact_bytes"] / 1024**2, 1),
        }
        for m in benchmark["models"]
    ]
    st.dataframe(
        pd.DataFrame(rows).sort_values("val ROC-AUC", ascending=False),
        hide_index=True,
        use_container_width=True,
    )

    selection = benchmark.get("selection", {})
    if selection:
        st.info(f"**Champion: {selection['champion']}** — {selection['rule']}")
        st.subheader("Paired comparisons against the leader")
        st.dataframe(
            pd.DataFrame(selection["paired_comparisons"]),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "Paired bootstrap on identical resampled rows. Comparing two independent "
            "confidence intervals would call a 0.014 AUC gap a tie."
        )

    scorecard = load_json("reports/scorecard/scorecard.json")
    if scorecard:
        st.subheader("Traditional scorecard challenger")
        st.dataframe(
            pd.DataFrame(
                [
                    {"split": split, **{
                        k: scorecard["reports"][split][k]
                        for k in ("roc_auc", "pr_auc", "brier", "ks")
                    }}
                    for split in ("train", "validation", "test")
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )


def screen_calibration() -> None:
    st.header("Calibration")
    comparison = load_csv("reports/calibration/calibration_comparison.csv")
    if comparison.empty:
        missing("Calibration record", "make calibrate")
        return
    st.dataframe(comparison, hide_index=True, use_container_width=True)
    curves = PATHS.reports / "calibration" / "calibration_curves.png"
    if curves.exists():
        st.image(str(curves), use_container_width=True)
    st.caption(
        "Selection reads the out-of-fold row only. Isotonic scores a perfect in-sample "
        "ECE and is the worst method on test - selecting on in-sample calibration picks "
        "the most overfitting method every time."
    )


def screen_threshold() -> None:
    st.header("Threshold lab")
    record = load_json("reports/decisioning/threshold_lab.json")
    sweep = load_csv("reports/decisioning/threshold_sweep.csv")
    if not record or sweep.empty:
        missing("Threshold lab", "make threshold")
        return

    st.warning(
        "SIMULATED ECONOMICS. The cost matrix is invented and configurable; it "
        "demonstrates a method and is not any lender's real cost structure."
    )
    best = record["optimal"]
    columns = st.columns(4)
    columns[0].metric("Cost-optimal threshold", f"{best['threshold']:.4f}")
    columns[1].metric("Recall there", f"{best['recall']:.3f}")
    columns[2].metric("Flag rate", f"{best['flag_rate']:.3f}")
    columns[3].metric(
        "vs default 0.50", f"{best['cost_saving_share']:.1%}", "cheaper"
    )

    chosen = st.slider(
        "Explore a threshold", 0.0, 0.6, float(best["threshold"]), 0.005
    )
    nearest = sweep.iloc[(sweep["threshold"] - chosen).abs().argsort().iloc[0]]
    columns = st.columns(5)
    columns[0].metric("Recall", f"{nearest['recall']:.4f}")
    columns[1].metric("Precision", f"{nearest['precision']:.4f}")
    columns[2].metric("Approval rate", f"{nearest['approval_rate']:.4f}")
    columns[3].metric("False negatives", f"{int(nearest['fn']):,}")
    columns[4].metric("False positives", f"{int(nearest['fp']):,}")

    st.line_chart(
        sweep.set_index("threshold")[["recall", "precision", "approval_rate"]]
    )
    st.subheader("Sensitivity to the cost assumption")
    st.dataframe(
        pd.DataFrame(record["sensitivity"]), hide_index=True, use_container_width=True
    )


def screen_explainability() -> None:
    st.header("Explainability")
    importance = load_csv("reports/explainability/global_importance.csv")
    if importance.empty:
        missing("Explainability record", "make explain")
        return
    st.subheader("Global drivers")
    st.bar_chart(importance.head(15).set_index("feature")["mean_abs_shap"])

    examples = load_json("reports/explainability/examples.json")
    if examples:
        st.subheader("Worked local explanations")
        choice = st.radio("Applicant", list(examples), horizontal=True)
        example = examples[choice]
        st.metric(
            "Calibrated probability", f"{example.get('calibrated_risk', 0):.4%}"
        )
        left, right = st.columns(2)
        left.markdown("**Raises risk**")
        left.dataframe(
            pd.DataFrame(example["risk_increasing"])[["reason", "feature", "contribution"]],
            hide_index=True,
            use_container_width=True,
        )
        right.markdown("**Lowers risk**")
        right.dataframe(
            pd.DataFrame(example["risk_reducing"])[["reason", "feature", "contribution"]],
            hide_index=True,
            use_container_width=True,
        )
    st.caption(
        "Reason phrases are deterministic templates keyed to a feature and selected by "
        "the sign of its SHAP contribution. No text is generated; identical inputs always "
        "produce identical wording."
    )


def screen_fairness() -> None:
    st.header("Fairness centre")
    metrics = load_csv("reports/fairness/subgroup_metrics.csv")
    disparities = load_csv("reports/fairness/disparity_summary.csv")
    if metrics.empty:
        missing("Fairness record", "make explain")
        return

    st.error(
        "This page **measures** subgroup behaviour. It is not a fairness "
        "certification, and no conclusion of legal compliance may be drawn from it."
    )
    st.subheader("Disparity summary")
    st.dataframe(disparities, hide_index=True, use_container_width=True)
    st.subheader("Group detail")
    st.dataframe(metrics, hide_index=True, use_container_width=True)
    st.caption(
        "Fairness criteria are mutually incompatible when base rates differ: a model "
        "cannot satisfy equalised odds and calibration at the same time. Any single "
        "passing metric is a choice of criterion, not a verdict."
    )


def screen_monitoring() -> None:
    st.header("Monitoring")
    record = load_json("reports/monitoring/monitoring.json")
    if not record:
        missing("Monitoring record", "make monitor")
        return
    st.warning(record["label"])
    held_out = record["held_out_evaluation"]
    columns = st.columns(3)
    columns[0].metric("Score PSI (held-out)", f"{held_out['score_drift']['psi']:.4f}")
    columns[1].metric("Test ROC-AUC", f"{held_out['performance']['roc_auc']:.4f}")
    columns[2].metric("Schema intact", str(held_out["data_quality"]["schema_intact"]))

    st.subheader("Feature drift (held-out)")
    st.dataframe(
        pd.DataFrame(held_out["feature_drift"]), hide_index=True, use_container_width=True
    )
    st.subheader("Drift simulation")
    st.dataframe(
        pd.DataFrame(record["drift_simulations"])[
            ["name", "description", "worst_feature", "max_feature_psi", "score_psi", "detected"]
        ],
        hide_index=True,
        use_container_width=True,
    )


def screen_governance() -> None:
    st.header("Governance")
    tabs = st.tabs(["Model card", "Data card", "Validation report", "Limitations"])
    for tab, path in zip(
        tabs,
        (
            "model_cards/MODEL_CARD.md",
            "model_cards/DATA_CARD.md",
            "validation_reports/MODEL_VALIDATION_REPORT.md",
            "KNOWN_LIMITATIONS.md",
        ),
        strict=True,
    ):
        with tab:
            text = load_markdown(path)
            if text:
                st.markdown(text)
            else:
                missing(path, "make governance")


def screen_tuning() -> None:
    st.header("Hyperparameter optimisation")
    record = load_json("reports/tuning/study.json")
    if not record:
        missing("Tuning study", "make tune")
        return

    columns = st.columns(4)
    columns[0].metric("Baseline CV AUC", f"{record['baseline_cv_auc']:.6f}")
    columns[1].metric("Best CV AUC", f"{record['best_cv_auc']:.6f}")
    columns[2].metric("Improvement", f"{record['improvement']:+.6f}")
    columns[3].metric("Verdict", "ACCEPTED" if record["accepted"] else "REJECTED")

    st.write(record["verdict"])
    trials = pd.DataFrame(record["trials"])
    completed = trials[trials["state"] == "COMPLETE"]
    if len(completed):
        st.line_chart(completed.set_index("number")["cv_auc"])
    st.dataframe(trials, hide_index=True, use_container_width=True)
    st.caption(
        f"An improvement counts only above the {record['noise_floor']} noise floor. "
        "Below it the gain is indistinguishable from cross-validation variance, and "
        "shipping it would claim something the evidence does not support."
    )


def screen_counterfactual() -> None:
    st.header("Counterfactual explorer")
    st.warning(
        "COUNTERFACTUAL MODEL SCENARIO. Shows how this model responds to a changed "
        "input. Not a causal effect, not financial advice, not a guarantee."
    )
    gold = PATHS.gold / "application_features.parquet"
    calibration = load_json("reports/calibration/calibration.json")
    threshold = load_json("reports/decisioning/threshold_lab.json")
    if not gold.exists() or not calibration or not threshold:
        missing("Model artefacts", "make pipeline")
        return

    import joblib

    from credit_risk.decisioning.policy import build_policy
    from credit_risk.explainability.counterfactual import explore

    frame = pd.read_parquet(gold).head(200)
    model = joblib.load(PATHS.root / calibration["artifact"]["path"])
    policy_record = threshold["policy"]
    policy = build_policy(
        review_threshold=policy_record["review_threshold"],
        decline_threshold=policy_record["decline_threshold"],
        version=policy_record["version"],
    )

    identifier = st.selectbox("Applicant", frame["SK_ID_CURR"].tolist())
    row = frame[frame["SK_ID_CURR"] == identifier].drop(columns=["TARGET"]).iloc[0]
    steps = st.slider("Points per feature", 5, 21, 9, 2)

    result = explore(model, row, policy, steps=steps)
    columns = st.columns(3)
    columns[0].metric("Baseline risk", f"{result.baseline_risk:.4%}")
    columns[1].metric("Band", result.baseline_band)
    columns[2].metric("Simulated decision", result.baseline_decision)

    for scan in result.scans:
        st.subheader(scan["label"])
        points = pd.DataFrame(scan["points"])
        st.line_chart(points.set_index("value")["risk"])
        if scan["note"]:
            st.caption(scan["note"])

    if result.decision_changes:
        st.subheader("Where the simulated decision would change")
        st.dataframe(
            pd.DataFrame(result.decision_changes),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info(
            "No single actionable change flips the simulated decision for this applicant."
        )

    st.caption(
        "Only features an applicant could plausibly change are explorable. There is no "
        "slider for age or gender: nudging those to watch the score move is a fairness "
        "probe, not a counterfactual."
    )


def screen_registry() -> None:
    st.header("Model registry")
    record = load_json("reports/registry/registry.json")
    if not record:
        missing("Registry", "make register")
        return
    state = record["state"]
    champion = state.get("champion") or {}
    policy = state.get("policy") or {}

    columns = st.columns(3)
    columns[0].metric("Serving", champion.get("name", "-"))
    columns[1].metric("Version", champion.get("version", "-"))
    columns[2].metric("MLflow runs", record["mlflow_runs_total"])

    st.subheader("Registered versions")
    st.dataframe(
        pd.DataFrame(state.get("versions", [])), hide_index=True, use_container_width=True
    )
    st.caption(
        "Exactly one champion at a time: promotion retires the incumbent in the same "
        "transaction, because two champions means the serving path is ambiguous."
    )
    if policy:
        st.subheader("Active policy")
        st.json(policy)


def screen_audit() -> None:
    st.header("Audit trail")
    try:
        from database.repository import audit_trail, session_scope, summary
    except ImportError:
        missing("Database layer", "pip install -e .")
        return

    try:
        with session_scope() as session:
            counts = summary(session)
            events = audit_trail(session, limit=200)
    except Exception as error:  # noqa: BLE001
        st.warning(f"Audit database unavailable: {error}")
        return

    if not counts["predictions"]:
        st.info(
            "No predictions recorded yet. Score an applicant through the API "
            "(`make api`, then POST /predict) and it will appear here."
        )
        return

    columns = st.columns(4)
    columns[0].metric("Predictions", counts["predictions"])
    columns[1].metric("Reviews", counts["reviews"])
    columns[2].metric("Overrides", counts["overrides"])
    columns[3].metric("Override rate", f"{counts['override_rate']:.1%}")

    st.dataframe(pd.DataFrame(events), hide_index=True, use_container_width=True)
    st.caption(
        "Every row links to the model version and policy version that produced it, so a "
        "decision can be re-derived later from the exact pair that made it. The scored "
        "payload itself is never stored - only its digest."
    )


def screen_analyst() -> None:
    st.header("Analyst assistant")
    st.info(
        "Answers questions about **the platform's own evidence**. It retrieves facts from "
        "committed report files first and phrases them second; it refuses lending "
        "questions and answers 'unavailable' rather than improvising."
    )
    from credit_risk.assistant.analyst import EXAMPLE_QUESTIONS, ask

    example = st.selectbox("Example questions", ("",) + EXAMPLE_QUESTIONS)
    question = st.text_input("Question", value=example)
    if not question:
        return

    use_model = st.checkbox(
        "Use the language model to phrase the answer (needs ANTHROPIC_API_KEY)",
        value=False,
    )
    answer = ask(question, allow_model=use_model)
    if answer.refused:
        st.error(answer.answer)
        return
    if answer.mode == "unavailable":
        st.warning(answer.answer)
        return

    st.markdown(answer.answer)
    if answer.sources:
        st.caption("Sources: " + ", ".join(f"`{source}`" for source in answer.sources))
    with st.expander(f"Retrieved facts ({len(answer.facts)})"):
        st.dataframe(pd.DataFrame(answer.facts), hide_index=True, use_container_width=True)


SCREENS = {
    "Executive overview": screen_overview,
    "Applicant scoring": screen_scoring,
    "Model comparison": screen_models,
    "Calibration": screen_calibration,
    "Threshold lab": screen_threshold,
    "Explainability": screen_explainability,
    "Fairness centre": screen_fairness,
    "Monitoring": screen_monitoring,
    "Tuning": screen_tuning,
    "Counterfactuals": screen_counterfactual,
    "Model registry": screen_registry,
    "Audit trail": screen_audit,
    "Analyst assistant": screen_analyst,
    "Governance": screen_governance,
}


def main() -> None:
    st.title("Credit Risk Decision Intelligence Platform")
    st.warning(BANNER)
    choice = st.sidebar.radio("Screen", list(SCREENS))
    st.sidebar.caption(
        "Every figure on every screen is read from a committed evidence file under "
        "`reports/`. This dashboard computes no metrics of its own."
    )
    SCREENS[choice]()


main()
