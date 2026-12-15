"""Phase 20 - the credit-risk dashboard.

This is a **view**, not a model. It holds no ML logic: every number on every
screen is read from a committed evidence file or fetched from the API. That
separation is the point - a dashboard that recomputes its own metrics is a
second implementation waiting to disagree with the first.

    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_root / "src"))
    sys.path.insert(0, str(_root))

import altair as alt
import pandas as pd
import streamlit as st
from credit_risk.config.paths import PATHS

st.set_page_config(
    page_title="Credit Risk Decision Intelligence",
    page_icon="📊",
    layout="wide",
)

BANNER = (
    "**SIMULATION ONLY — Demonstration platform.** Trained on the public Home Credit dataset. "
    "Not connected to any lender; every decision shown is *simulated* and must "
    "not be used for any real credit decision."
)
API_URL = os.environ.get("CREDIT_RISK_API", "http://localhost:8000").rstrip("/")

# Chart colours: the validated categorical slots (blue, orange, aqua, red) plus a
# neutral grey used to recede everything that is not the point of the chart.
BLUE, ORANGE, AQUA, RED, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#e34948", "#898781"

VERDICT_MARK = {
    "PASS": "✓ PASS",
    "REVIEW": "! REVIEW",
    "NOT AVAILABLE": "– NOT AVAILABLE",
    "SIMULATED": "~ SIMULATED",
}

_STYLE = """
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px;}
h1 {font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0.1rem;}
h2 {font-weight: 650; letter-spacing: -0.01em; padding-top: 0.6rem;}
[data-testid="stMetricValue"] {font-weight: 650;}
[data-testid="stMetricLabel"] {opacity: 0.7;}
[data-testid="stExpander"] {border-radius: 0.6rem;}
</style>
"""


def api_request(path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        f"{API_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
        return json.loads(response.read().decode("utf-8"))


@st.cache_data(ttl=10, show_spinner=False)
def api_online() -> bool:
    try:
        request = urllib.request.Request(f"{API_URL}/health")
        with urllib.request.urlopen(request, timeout=2):  # noqa: S310
            return True
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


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


def show_table(frame: pd.DataFrame, **kwargs: Any) -> None:
    st.dataframe(frame, hide_index=True, width="stretch", **kwargs)


def show_chart(chart: alt.Chart | alt.LayerChart, data: pd.DataFrame | None = None) -> None:
    """Render a chart; every chart keeps a table twin so no value is tooltip-only."""
    st.altair_chart(
        chart.configure_view(stroke=None)
        .configure_axis(
            domain=False,
            ticks=False,
            labelFontSize=12,
            titleFontSize=12,
            titleFontWeight="normal",
            titlePadding=10,
        )
        .configure_legend(labelFontSize=12),
        width="stretch",
    )
    if data is not None:
        with st.expander("Table view"):
            show_table(data)


def as_percent(frame: pd.DataFrame, columns: list[str], digits: int = 1) -> pd.DataFrame:
    shown = frame.copy()
    for column in columns:
        shown[column] = shown[column].map(lambda v: f"{v:.{digits}%}")
    return shown


def hbar(
    frame: pd.DataFrame,
    category: str,
    value: str,
    *,
    value_title: str,
    fmt: str,
    axis_format: str | None = None,
    domain: tuple[float, float] | None = None,
    labels: bool = True,
    color: str = BLUE,
) -> alt.LayerChart:
    """Horizontal bars in the order of `frame`, one colour, optional end labels."""
    scale = alt.Scale(domain=list(domain)) if domain else alt.Undefined
    base = alt.Chart(frame).encode(
        y=alt.Y(
            f"{category}:N", sort=list(frame[category]), title=None, axis=alt.Axis(labelLimit=320)
        ),
        x=alt.X(
            f"{value}:Q",
            title=value_title,
            scale=scale,
            axis=alt.Axis(format=axis_format) if axis_format else alt.Axis(),
        ),
        tooltip=[
            alt.Tooltip(f"{category}:N", title=category.title()),
            alt.Tooltip(f"{value}:Q", title=value_title, format=fmt),
        ],
    )
    bars = base.mark_bar(size=18, cornerRadiusEnd=4, color=color)
    layers = [bars]
    if labels:
        layers.append(
            base.mark_text(align="left", dx=6, fontSize=12).encode(
                text=alt.Text(f"{value}:Q", format=fmt)
            )
        )
    return alt.layer(*layers).properties(height=32 * len(frame) + 90)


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

    columns = st.columns([1.5, 1.3, 1, 1.3, 1])
    columns[0].metric("Champion model", champion, border=True)
    delta = None
    if baseline:
        v0 = baseline["champion"]["reports"]["test"]["roc_auc"]
        delta = f"{test['roc_auc'] - v0:+.4f} vs V0"
    columns[1].metric("Test ROC-AUC", f"{test['roc_auc']:.4f}", delta, border=True)
    columns[2].metric("Test Gini", f"{test['gini']:.3f}", border=True)
    if calibration:
        method = calibration["selection"]["method"]
        bias = calibration["test"][method]["calibration_bias"]
        columns[3].metric(f"Calibration bias ({method})", f"{bias:+.5f}", border=True)
    if threshold:
        columns[4].metric(
            "Review threshold", f"{threshold['policy']['review_threshold']:.3f}", border=True
        )

    left, right = st.columns([3, 2], gap="large")
    if threshold:
        with left:
            st.subheader("Simulated decision mix")
            rates = threshold["action_rates"]["test"]
            mix = pd.DataFrame(
                {
                    "Decision": [k.replace("_", " ").title() for k in rates],
                    "Share": list(rates.values()),
                }
            )
            show_chart(
                hbar(
                    mix,
                    "Decision",
                    "Share",
                    value_title="Share of applicants",
                    fmt=".1%",
                    axis_format="%",
                    domain=(0, 1),
                ),
                as_percent(mix, ["Share"]),
            )
            st.caption(
                "SIMULATED policy outcomes on the held-out split. The dataset contains no "
                "lender underwriting policy, so these are not real approval rates."
            )

    if validation:
        dimensions = pd.DataFrame(validation["dimensions"])
        with right:
            st.subheader("Validation status")
            st.info(
                f"**{validation['global_status']}**  \nNOT APPROVED FOR REAL CREDIT DECISIONS",
                icon="🛡️",
            )
            counts = dimensions["verdict"].value_counts()
            tiles = st.columns(2)
            for index, verdict in enumerate(("PASS", "REVIEW", "NOT AVAILABLE", "SIMULATED")):
                tiles[index % 2].metric(
                    VERDICT_MARK[verdict], int(counts.get(verdict, 0)), border=True
                )
        st.subheader("Validation dimensions")
        shown = dimensions[["dimension", "verdict", "detail"]].copy()
        shown["verdict"] = shown["verdict"].map(lambda v: VERDICT_MARK.get(v, v))
        show_table(
            shown.rename(
                columns={"dimension": "Dimension", "verdict": "Verdict", "detail": "Detail"}
            ),
            column_config={"Detail": st.column_config.TextColumn(width="large")},
            height=36 * len(shown) + 40,
        )


def screen_scoring() -> None:
    st.header("Applicant decision")
    st.caption(
        "Scores through the persisted artefact - the same code path the API uses. "
        "No model is constructed in this dashboard."
    )
    demo = load_json("data/demo/synthetic_applicants.json")
    if not demo:
        missing("Synthetic demo bundle", "python scripts/export_demo_applicants.py")
        return

    options = {row["label"]: row for row in demo["applicants"]}
    selected = options[st.selectbox("Synthetic applicant", list(options), key="score_demo")]
    if not st.button("Run simulated decision", type="primary"):
        st.info("A schema-valid synthetic example is ready. No real applicant data is used.")
        return
    try:
        result = api_request("/predict", {"applicant": selected["features"], "explain": True})
    except (urllib.error.URLError, TimeoutError) as error:
        st.error(f"API unavailable: {error}. Start it with `make api`.")
        return
    st.session_state["prediction_id"] = result["prediction_id"]

    columns = st.columns(3)
    columns[0].metric(
        "Probability of payment difficulty", f"{result['risk_probability']:.2%}", border=True
    )
    columns[1].metric("Risk band", result["risk_band"], border=True)
    columns[2].metric("Simulated decision", result["simulated_decision"], border=True)
    st.caption(
        "'Probability of payment difficulty' is deliberate wording: the label is an "
        "early-instalment lateness flag, not a Basel default."
    )

    with st.expander("Applicant attributes"):
        st.json(selected["features"])
    if result.get("explanation"):
        st.subheader("Deterministic reason codes")
        explanation = result["explanation"]
        show_table(pd.DataFrame(explanation["risk_increasing"] + explanation["risk_reducing"]))

    st.subheader("Human review")
    reviewer = st.text_input("Reviewer", value="jury-demo")
    decision = st.selectbox("Reviewed decision", ["ACCEPT", "MANUAL_REVIEW", "DECLINE"])
    reason = st.text_input("Review rationale", value="Synthetic jury demonstration review")
    if st.button("Record simulated review"):
        try:
            review = api_request(
                "/review",
                {
                    "prediction_id": result["prediction_id"],
                    "reviewer": reviewer,
                    "new_decision": decision,
                    "reason": reason,
                },
            )
            st.success(f"Review recorded: {review['review_id']}")
        except urllib.error.HTTPError as error:
            st.error(error.read().decode("utf-8"))


def screen_models() -> None:
    st.header("Model comparison")
    benchmark = load_json("reports/models/benchmark.json")
    if not benchmark:
        missing("Benchmark", "make train")
        return

    selection = benchmark.get("selection", {})
    champion = next(
        (m for m in benchmark["models"] if m["name"] == selection.get("champion")),
        benchmark["models"][0],
    )
    test = champion["reports"]["test"]
    columns = st.columns(5)
    columns[0].metric("ROC-AUC", f"{test['roc_auc']:.4f}", border=True)
    columns[1].metric("PR-AUC", f"{test['pr_auc']:.3f}", border=True)
    columns[2].metric("KS", f"{test['ks']:.3f}", border=True)
    columns[3].metric("Brier", f"{test['brier']:.4f}", border=True)
    columns[4].metric("Top-decile lift", f"{test['top_decile_lift']:.2f}×", border=True)
    st.caption(f"Champion **{champion['name']}**, held-out test split.")

    baseline = load_json("reports/baseline/baseline_metrics.json")
    scorecard = load_json("reports/scorecard/scorecard.json")
    standing = [(f"{champion['name']} (champion)", test["roc_auc"], True)]
    if scorecard:
        standing.append(("Scorecard challenger", scorecard["reports"]["test"]["roc_auc"], False))
    if baseline:
        standing.append(
            ("Legacy V0 baseline", baseline["champion"]["reports"]["test"]["roc_auc"], False)
        )
    if len(standing) > 1:
        st.subheader("How the champion compares")
        compare = pd.DataFrame(standing, columns=["Model", "Test ROC-AUC", "Champion"])
        compare = compare.sort_values("Test ROC-AUC", ascending=False)
        base = alt.Chart(compare).encode(
            y=alt.Y(
                "Model:N", sort=list(compare["Model"]), title=None, axis=alt.Axis(labelLimit=260)
            ),
            x=alt.X(
                "Test ROC-AUC:Q",
                scale=alt.Scale(domain=[0.7, 0.8]),
                title="Test ROC-AUC (axis starts at 0.70)",
                axis=alt.Axis(format=".2f", tickCount=5),
            ),
            color=alt.condition(alt.datum.Champion, alt.value(BLUE), alt.value(GREY)),
            tooltip=["Model:N", alt.Tooltip("Test ROC-AUC:Q", format=".4f")],
        )
        stem = base.mark_rule(strokeWidth=2).encode(x2=alt.datum(0.7))
        dot = base.mark_point(filled=True, size=170, opacity=1)
        text = base.mark_text(align="left", dx=12, fontSize=12, color=GREY).encode(
            text=alt.Text("Test ROC-AUC:Q", format=".4f")
        )
        show_chart(
            alt.layer(stem, dot, text).properties(height=46 * len(compare) + 100),
            compare[["Model", "Test ROC-AUC"]],
        )

    st.subheader("Benchmark")
    rows = [
        {
            "Model": m["name"],
            "Val ROC-AUC": m["reports"]["validation"]["roc_auc"],
            "Test ROC-AUC": m["reports"]["test"]["roc_auc"],
            "PR-AUC": m["reports"]["test"]["pr_auc"],
            "Brier": m["reports"]["test"]["brier"],
            "KS": m["reports"]["test"]["ks"],
            "Fit (s)": m["fit_seconds"],
            "Artefact (MB)": round(m["artifact_bytes"] / 1024**2, 1),
        }
        for m in benchmark["models"]
    ]
    show_table(pd.DataFrame(rows).sort_values("Val ROC-AUC", ascending=False))

    if selection:
        st.info(f"**Champion: {selection['champion']}** — {selection['rule']}")
        st.subheader("Paired comparisons against the leader")
        paired = pd.DataFrame(selection["paired_comparisons"])
        if paired.empty:
            st.caption(
                "Only one candidate was benchmarked, so there is nothing to pair it "
                "against. Benchmark more candidates with `make train` to populate this."
            )
        else:
            show_table(paired)
            st.caption(
                "Paired bootstrap on identical resampled rows. Comparing two independent "
                "confidence intervals would call a 0.014 AUC gap a tie."
            )

    if scorecard:
        st.subheader("Traditional scorecard challenger")
        show_table(
            pd.DataFrame(
                [
                    {
                        "Split": split.title(),
                        **{
                            label: scorecard["reports"][split][key]
                            for label, key in (
                                ("ROC-AUC", "roc_auc"),
                                ("PR-AUC", "pr_auc"),
                                ("Brier", "brier"),
                                ("KS", "ks"),
                            )
                        },
                    }
                    for split in ("train", "validation", "test")
                ]
            )
        )


def screen_calibration() -> None:
    st.header("Calibration")
    comparison = load_csv("reports/calibration/calibration_comparison.csv")
    if comparison.empty:
        missing("Calibration record", "make calibrate")
        return
    shown = comparison[
        [
            "split",
            "label",
            "roc_auc",
            "brier",
            "calibration_bias",
            "expected_calibration_error",
            "max_calibration_error",
        ]
    ].rename(
        columns={
            "split": "Split",
            "label": "Method",
            "roc_auc": "ROC-AUC",
            "brier": "Brier",
            "calibration_bias": "Bias",
            "expected_calibration_error": "ECE",
            "max_calibration_error": "Max calibration error",
        }
    )
    for column in ("ROC-AUC", "Brier", "ECE", "Max calibration error"):
        shown[column] = shown[column].map(lambda v: f"{v:.4f}")
    shown["Bias"] = shown["Bias"].map(lambda v: f"{v:+.4f}")
    show_table(shown)
    curves = PATHS.reports / "calibration" / "calibration_curves.png"
    if curves.exists():
        st.image(str(curves), width="stretch")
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
    columns[0].metric("Cost-optimal threshold", f"{best['threshold']:.3f}", border=True)
    columns[1].metric("Recall there", f"{best['recall']:.1%}", border=True)
    columns[2].metric("Flag rate", f"{best['flag_rate']:.1%}", border=True)
    columns[3].metric(
        "Cost saving vs 0.50",
        f"{best['cost_saving_share']:.1%}",
        border=True,
        help="Simulated expected-cost reduction against the default 0.50 threshold.",
    )

    chosen = st.slider("Explore a threshold", 0.0, 0.6, float(best["threshold"]), 0.005)
    nearest = sweep.iloc[(sweep["threshold"] - chosen).abs().argsort().iloc[0]]
    columns = st.columns(5)
    columns[0].metric("Recall", f"{nearest['recall']:.1%}", border=True)
    columns[1].metric("Precision", f"{nearest['precision']:.1%}", border=True)
    columns[2].metric("Approval rate", f"{nearest['approval_rate']:.1%}", border=True)
    columns[3].metric("False negatives", f"{int(nearest['fn']):,}", border=True)
    columns[4].metric("False positives", f"{int(nearest['fp']):,}", border=True)

    labels = {"recall": "Recall", "precision": "Precision", "approval_rate": "Approval rate"}
    long = (
        sweep[["threshold", *labels]]
        .rename(columns=labels)
        .melt("threshold", var_name="Metric", value_name="Value")
    )
    nearest_point = alt.selection_point(
        fields=["threshold"], nearest=True, on="pointerover", empty=False
    )
    line = alt.Chart(long).encode(
        x=alt.X("threshold:Q", title="Decision threshold"),
        y=alt.Y("Value:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color(
            "Metric:N",
            scale=alt.Scale(domain=list(labels.values()), range=[BLUE, ORANGE, AQUA]),
            legend=alt.Legend(orient="top", title=None),
        ),
    )
    hover = (
        line.mark_point(size=60, filled=True, opacity=0)
        .encode(tooltip=["threshold:Q", "Metric:N", alt.Tooltip("Value:Q", format=".1%")])
        .add_params(nearest_point)
    )
    marker = (
        alt.Chart(pd.DataFrame({"threshold": [chosen]}))
        .mark_rule(color=GREY, strokeWidth=1.5)
        .encode(x="threshold:Q")
    )
    show_chart(
        alt.layer(line.mark_line(strokeWidth=2.5), hover, marker).properties(height=380),
    )

    st.subheader("Sensitivity to the cost assumption")
    show_table(pd.DataFrame(record["sensitivity"]))


def screen_explainability() -> None:
    st.header("Explainability")
    importance = load_csv("reports/explainability/global_importance.csv")
    if importance.empty:
        missing("Explainability record", "make explain")
        return
    st.subheader("Global drivers")
    top = importance.head(15)[["feature", "mean_abs_shap"]].rename(
        columns={"feature": "Feature", "mean_abs_shap": "Mean |SHAP|"}
    )
    show_chart(
        hbar(
            top,
            "Feature",
            "Mean |SHAP|",
            value_title="Mean |SHAP| (average impact on the score)",
            fmt=".3f",
            labels=False,
        ),
        top,
    )

    examples = load_json("reports/explainability/examples.json")
    if examples:
        st.subheader("Worked local explanations")
        choice = st.radio("Applicant", list(examples), horizontal=True)
        example = examples[choice]
        st.metric("Calibrated probability", f"{example.get('calibrated_risk', 0):.2%}", border=True)
        raises = pd.DataFrame(example["risk_increasing"])
        lowers = pd.DataFrame(example["risk_reducing"])
        raises["Effect"], lowers["Effect"] = "Raises risk", "Lowers risk"
        raises["contribution"] = raises["contribution"].abs()
        lowers["contribution"] = -lowers["contribution"].abs()
        both = pd.concat([raises, lowers]).sort_values("contribution", ascending=False)
        both = both.rename(columns={"reason": "Reason", "contribution": "Contribution"})
        chart = (
            alt.Chart(both)
            .mark_bar(size=16, cornerRadiusEnd=4)
            .encode(
                y=alt.Y(
                    "Reason:N", sort=list(both["Reason"]), title=None, axis=alt.Axis(labelLimit=380)
                ),
                x=alt.X("Contribution:Q", title="SHAP contribution to the score"),
                color=alt.Color(
                    "Effect:N",
                    scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=[RED, BLUE]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=["Reason:N", "feature:N", alt.Tooltip("Contribution:Q", format=".3f")],
            )
            .properties(height=30 * len(both) + 110)
        )
        show_chart(chart, both[["Effect", "Reason", "feature", "Contribution"]])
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
    st.subheader("Flag-rate range across groups")
    spread = disparities[["attribute", "flag_rate_min", "flag_rate_max"]].rename(
        columns={
            "attribute": "Attribute",
            "flag_rate_min": "Lowest group",
            "flag_rate_max": "Highest group",
        }
    )
    base = alt.Chart(spread).encode(
        y=alt.Y("Attribute:N", sort=list(spread["Attribute"]), title=None)
    )
    stem = base.mark_rule(color=GREY, strokeWidth=3).encode(
        x=alt.X("Lowest group:Q", title="Share of group flagged", axis=alt.Axis(format="%")),
        x2="Highest group:Q",
    )
    low = base.mark_point(filled=True, size=130, color=BLUE, opacity=1).encode(
        x="Lowest group:Q", tooltip=["Attribute:N", alt.Tooltip("Lowest group:Q", format=".1%")]
    )
    high = base.mark_point(filled=True, size=130, color=ORANGE, opacity=1).encode(
        x="Highest group:Q", tooltip=["Attribute:N", alt.Tooltip("Highest group:Q", format=".1%")]
    )
    show_chart(
        alt.layer(stem, low, high).properties(height=44 * len(spread) + 100),
        as_percent(spread, ["Lowest group", "Highest group"]),
    )
    st.caption("Blue = group with the lowest flag rate, orange = highest. Longer line = wider gap.")

    st.subheader("Disparity summary")
    summary = as_percent(
        disparities,
        ["flag_rate_min", "flag_rate_max", "flag_rate_gap", "tpr_gap", "fpr_gap", "event_rate_gap"],
    )
    summary["four_fifths_ratio"] = summary["four_fifths_ratio"].map(lambda v: f"{v:.2f}")
    summary["auc_gap"] = summary["auc_gap"].map(lambda v: f"{v:.3f}")
    summary["passes_four_fifths_screen"] = summary["passes_four_fifths_screen"].map(
        lambda v: "✓ pass" if v else "✗ fail"
    )
    show_table(summary)
    with st.expander("Group detail"):
        show_table(metrics)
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
    columns[0].metric("Score PSI (held-out)", f"{held_out['score_drift']['psi']:.4f}", border=True)
    columns[1].metric("Test ROC-AUC", f"{held_out['performance']['roc_auc']:.4f}", border=True)
    columns[2].metric(
        "Schema intact",
        "Yes" if held_out["data_quality"]["schema_intact"] else "No",
        border=True,
    )

    st.subheader("Feature drift (held-out)")
    drift = pd.DataFrame(held_out["feature_drift"])
    worst = drift["psi"].max()
    st.caption(
        f"Population Stability Index per feature. Worst feature: **{worst:.4f}** "
        "(conventionally < 0.10 is stable, 0.10–0.25 moderate, > 0.25 major)."
    )
    show_table(
        drift,
        column_config={
            "psi": st.column_config.ProgressColumn(
                "PSI", format="%.4f", min_value=0.0, max_value=0.25
            ),
        },
    )
    st.subheader("Drift simulation")
    simulation = pd.DataFrame(record["drift_simulations"])[
        ["name", "detected", "max_feature_psi", "score_psi", "worst_feature", "description"]
    ]
    simulation["detected"] = simulation["detected"].map(lambda v: "✓ detected" if v else "✗ missed")
    show_table(simulation)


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
    columns[0].metric("Baseline CV AUC", f"{record['baseline_cv_auc']:.5f}", border=True)
    columns[1].metric("Best CV AUC", f"{record['best_cv_auc']:.5f}", border=True)
    columns[2].metric("Improvement", f"{record['improvement']:+.5f}", border=True)
    columns[3].metric("Verdict", "ACCEPTED" if record["accepted"] else "REJECTED", border=True)

    st.write(record["verdict"])
    trials = pd.DataFrame(record["trials"])
    completed = trials[trials["state"] == "COMPLETE"]
    if len(completed):
        line = (
            alt.Chart(completed)
            .mark_line(strokeWidth=2.5, color=BLUE, point=True)
            .encode(
                x=alt.X("number:Q", title="Trial", axis=alt.Axis(tickMinStep=1)),
                y=alt.Y("cv_auc:Q", title="Cross-validated AUC", scale=alt.Scale(zero=False)),
                tooltip=["number:Q", alt.Tooltip("cv_auc:Q", format=".5f")],
            )
            .properties(height=300)
        )
        show_chart(line)
    with st.expander("All trials"):
        show_table(trials)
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
    demo = load_json("data/demo/synthetic_applicants.json")
    if not demo:
        missing("Synthetic demo bundle", "python scripts/export_demo_applicants.py")
        return
    options = {row["label"]: row for row in demo["applicants"]}
    selected = options[st.selectbox("Synthetic applicant", list(options), key="cf_demo")]
    steps = st.slider("Points per feature", 5, 21, 9, 2)
    try:
        result = api_request("/counterfactual", {"applicant": selected["features"], "steps": steps})
    except (urllib.error.URLError, TimeoutError) as error:
        st.error(f"API unavailable: {error}. Start it with `make api`.")
        return
    columns = st.columns(3)
    columns[0].metric("Baseline risk", f"{result['baseline_risk']:.2%}", border=True)
    columns[1].metric("Band", result["baseline_band"], border=True)
    columns[2].metric("Simulated decision", result["baseline_decision"], border=True)

    for scan in result["scans"]:
        st.subheader(scan["label"])
        points = pd.DataFrame(scan["points"])
        line = (
            alt.Chart(points)
            .mark_line(strokeWidth=2.5, color=BLUE, point=True)
            .encode(
                x=alt.X("value:Q", title=scan["label"]),
                y=alt.Y(
                    "risk:Q",
                    title="Predicted risk",
                    axis=alt.Axis(format="%"),
                    scale=alt.Scale(zero=False),
                ),
                tooltip=[
                    alt.Tooltip("value:Q", title=scan["label"]),
                    alt.Tooltip("risk:Q", title="Risk", format=".2%"),
                ],
            )
            .properties(height=270)
        )
        show_chart(line)
        if scan["note"]:
            st.caption(scan["note"])

    if result["decision_changes"]:
        st.subheader("Where the simulated decision would change")
        show_table(pd.DataFrame(result["decision_changes"]))
    else:
        st.info("No single actionable change flips the simulated decision for this applicant.")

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
    columns[0].metric("Serving", champion.get("name", "-"), border=True)
    columns[1].metric("Version", champion.get("version", "-"), border=True)
    columns[2].metric("MLflow runs", record["mlflow_runs_total"], border=True)

    st.subheader("Registered versions")
    show_table(pd.DataFrame(state.get("versions", [])))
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
        payload = api_request("/audit?limit=200")
        counts = payload["summary"]
        events = payload["events"]
    except (urllib.error.URLError, TimeoutError) as error:
        st.warning(f"Audit API unavailable: {error}. Start it with `make api`.")
        return

    if not counts["predictions"]:
        st.info(
            "No predictions recorded yet. Score an applicant in the **Applicant decision** "
            "section (or POST /predict) and it will appear here."
        )
        return

    columns = st.columns(4)
    columns[0].metric("Predictions", counts["predictions"], border=True)
    columns[1].metric("Reviews", counts["reviews"], border=True)
    columns[2].metric("Overrides", counts["overrides"], border=True)
    columns[3].metric("Override rate", f"{counts['override_rate']:.1%}", border=True)

    show_table(pd.DataFrame(events))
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
        show_table(pd.DataFrame(answer.facts))


FREDDIE = "reports/freddie"
ROLL_FROM = ["current", "30 days", "60 days", "90+ days", "REO"]
ROLL_TO = [*ROLL_FROM, "terminated 01", "terminated other", "missing"]
BAND_ORDER = {
    "FICO": ["<660", "660-699", "700-739", "740-779", "780+", "unavailable"],
    "LTV": ["<=60", "61-70", "71-80", "81-90", "91-95", ">95"],
    "DTI": ["<=30", "31-36", "37-43", "44-50", ">50", "unavailable"],
}
CONFIDENCE_MARK = {
    "HIGH": "✓ HIGH",
    "MEDIUM": "~ MEDIUM",
    "LOW": "! LOW",
    "UNKNOWN": "? UNKNOWN",
    "EMPTY": "– EMPTY",
}


def _period_label(value: Any) -> str:
    text = str(int(value))
    return f"{text[:4]}-{text[4:]}"


def _share_text(value: Any, digits: int = 1) -> str:
    return "" if pd.isna(value) else f"{value:.{digits}%}"


def screen_freddie() -> None:
    st.header("Freddie Mac CRT data profile")
    profile = load_json(f"{FREDDIE}/crt_profile.json")
    if not profile:
        missing(
            "Freddie Mac CRT profile",
            "python scripts/freddie_crt_ingest.py --source <folder> && "
            "python scripts/freddie_crt_profile.py",
        )
        return
    st.warning(
        "**DATA PROFILE ONLY.** No model is trained on this data. Column meanings are "
        "*inferred from the data* (no Freddie Mac dictionary was available) and each inference "
        "is graded below. Figures describe Credit Risk Transfer reference pools, not Freddie "
        "Mac's whole book. Loan-level records stay on the analyst's machine; this page shows "
        f"aggregates only, with cells under {profile['min_cell']} loans blanked."
    )

    ingest, latest = profile["ingest"], profile["latest"]
    main = ingest["main_layout"]
    columns = st.columns(5)
    columns[0].metric("Loan-month rows", f"{main['rows'] / 1e6:.1f} M", border=True)
    columns[1].metric("Deals", main["deals"], border=True)
    columns[2].metric("Reporting months", len(profile["periods"]), border=True)
    columns[3].metric(
        f"Active loans, {_period_label(profile['latest_period'])}",
        f"{latest['active_loans'] / 1e6:.2f} M",
        border=True,
    )
    columns[4].metric("90+ days or REO (active)", f"{latest['serious_dq_rate']:.2%}", border=True)

    st.subheader("Where the data comes from, and why it can be trusted")
    legacy, spi = ingest["legacy_layout"], ingest["spi_layout"]
    left, right = st.columns(2, gap="large")
    left.markdown(
        f"- **Archive** `{ingest['archive_name']}`, SHA-256 `{(ingest['archive_sha256'] or '')[:16]}...`\n"
        f"- **{sum(ingest['files_by_kind'].values()):,} files** checked against the archive: every "
        "size and CRC-32 matches, so the extraction is complete and uncorrupted\n"
        f"- **{main['files']} files, {main['rows']:,} rows** use the 90-column layout and were "
        "converted with an exact row-count reconciliation and exactly 89 pipes on every row\n"
        f"- **{legacy['files'] + spi['files']} files** ({', '.join(legacy['deals'] + spi['deals'])}) "
        f"use two other layouts ({legacy['loan_records']:,} fixed-width loan records and "
        f"{spi['loan_rows']:,} SPI rows) and are **not** included in the figures below"
    )
    checks = load_csv(f"{FREDDIE}/crt_checks.csv")
    if not checks.empty:
        shown = checks[["check", "what_it_tests", "passed", "total", "rate", "verdict"]].copy()
        shown["rate"] = shown["rate"].map(lambda v: f"{v:.2%}")
        shown["verdict"] = shown["verdict"].map(lambda v: "✓ PASS" if v == "PASS" else "! REVIEW")
        shown["passed"] = shown["passed"].map(lambda v: f"{int(v):,}")
        shown["total"] = shown["total"].map(lambda v: f"{int(v):,}")
        right.metric(
            "Cross-checks of the inferred layout",
            f"{profile['checks']['passed']} of {profile['checks']['total']} pass",
            border=True,
        )
        right.caption(
            "Each check tests a claim about what a column means, on the full data: for example "
            "that the newest month sits last in the payment history."
        )
        with st.expander("All checks"):
            show_table(
                shown, column_config={"what_it_tests": st.column_config.TextColumn(width="large")}
            )

    month = load_csv(f"{FREDDIE}/crt_by_month.csv")
    if not month.empty:
        st.subheader("The portfolio over the reporting window")
        month = month.assign(label=month["period"].map(_period_label))
        long = month.melt(
            "label", ["active_loans", "terminated_loans"], var_name="Loans", value_name="Count"
        ).replace({"active_loans": "Active", "terminated_loans": "Terminated (frozen records)"})
        base = alt.Chart(long).encode(
            x=alt.X("label:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Count:Q", title="Loan rows", axis=alt.Axis(format="~s")),
            color=alt.Color(
                "Loans:N",
                scale=alt.Scale(
                    domain=["Active", "Terminated (frozen records)"], range=[BLUE, GREY]
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["label:N", "Loans:N", alt.Tooltip("Count:Q", format=",")],
        )
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Rows per release**")
            show_chart(
                alt.layer(
                    base.mark_line(strokeWidth=2.5), base.mark_point(size=60, filled=True)
                ).properties(height=280),
                month[["label", "rows", "deals", "active_loans", "terminated_loans"]],
            )
        with right:
            st.markdown("**90+ days delinquent or REO, share of active loans**")
            rates = month.dropna(subset=["serious_dq_rate"])
            rate_chart = (
                alt.Chart(rates)
                .mark_line(
                    strokeWidth=2.5, color=ORANGE, point=alt.OverlayMarkDef(size=60, filled=True)
                )
                .encode(
                    x=alt.X("label:N", title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("serious_dq_rate:Q", title=None, axis=alt.Axis(format=".1%")),
                    tooltip=["label:N", alt.Tooltip("serious_dq_rate:Q", format=".2%")],
                )
                .properties(height=280)
            )
            show_chart(
                rate_chart,
                as_percent(
                    rates[["label", "dq_30_rate", "serious_dq_rate"]],
                    ["dq_30_rate", "serious_dq_rate"],
                    2,
                ),
            )
        last = month.iloc[-1]
        st.caption(
            f"**{last['terminated_loans'] / last['rows']:.0%} of the rows in the latest release are "
            "terminated loans.** Once a loan leaves a reference pool its record is frozen and repeated "
            "in every later release (verified: identical history, age and balance for all of them), so "
            "delinquency rates here use active loans only. Reference pools are selected loans, so these "
            "are not Freddie Mac portfolio rates."
        )

    deals = load_csv(f"{FREDDIE}/crt_by_deal.csv")
    if not deals.empty:
        st.subheader("Deals in the latest release")
        live = st.checkbox("Hide deals with no active loans left", value=True, key="crt_live")
        view = deals[deals["active_loans"] > 0] if live else deals
        vintage = (
            view.dropna(subset=["current_upb"])
            .groupby("deal_year", as_index=False)["current_upb"]
            .sum()
        )
        if not vintage.empty:
            vintage["Vintage"] = vintage["deal_year"].map(lambda y: f"20{int(y):02d}")
            vintage["UPB ($B)"] = vintage["current_upb"] / 1e9
            st.markdown("**Outstanding balance by deal year**")
            show_chart(
                hbar(
                    vintage[["Vintage", "UPB ($B)"]],
                    "Vintage",
                    "UPB ($B)",
                    value_title="Current unpaid balance, $ billions",
                    fmt=".2f",
                ),
                vintage[["Vintage", "UPB ($B)"]],
            )
        table = view.rename(
            columns={
                "deal": "Deal",
                "active_loans": "Active loans",
                "terminated_share": "Terminated",
                "current_upb": "Balance ($M)",
                "wa_fico": "FICO",
                "wa_ltv": "LTV",
                "wa_dti": "DTI",
                "wa_rate": "Rate %",
                "serious_dq_rate": "90+ / REO",
            }
        )[
            [
                "Deal",
                "Active loans",
                "Terminated",
                "Balance ($M)",
                "FICO",
                "LTV",
                "DTI",
                "Rate %",
                "90+ / REO",
            ]
        ].copy()
        table["Terminated"] = table["Terminated"].map(lambda v: f"{v:.0%}")
        table["Balance ($M)"] = table["Balance ($M)"].map(
            lambda v: "" if pd.isna(v) else f"{v / 1e6:,.0f}"
        )
        for col, digits in (("FICO", 0), ("LTV", 1), ("DTI", 1), ("Rate %", 2)):
            table[col] = table[col].map(lambda v, d=digits: "" if pd.isna(v) else f"{v:.{d}f}")
        table["90+ / REO"] = table["90+ / REO"].map(lambda v: _share_text(v, 2))
        show_table(table)
        st.caption(
            "Balance-weighted averages across active loans. Blank = fewer than 100 active loans."
        )

    dist = load_csv(f"{FREDDIE}/crt_distributions.csv")
    if not dist.empty:
        st.subheader("Credit profile of active loans")
        for column, dimension in zip(
            st.columns(3, gap="large"), ("FICO", "LTV", "DTI"), strict=True
        ):
            part = dist[dist["dimension"] == dimension].dropna(subset=["share"])
            chart = (
                alt.Chart(part)
                .mark_bar(color=BLUE, cornerRadiusEnd=4)
                .encode(
                    x=alt.X(
                        "bucket:N",
                        sort=BAND_ORDER[dimension],
                        title=None,
                        axis=alt.Axis(labelAngle=0),
                    ),
                    y=alt.Y("share:Q", title=None, axis=alt.Axis(format="%")),
                    tooltip=[
                        "bucket:N",
                        alt.Tooltip("share:Q", format=".1%"),
                        alt.Tooltip("loans:Q", format=","),
                    ],
                )
                .properties(height=230, title=dimension)
            )
            with column:
                show_chart(chart, as_percent(part[["bucket", "loans", "share"]], ["share"]))
        names = ("Purpose", "Occupancy", "Property type", "Channel", "State (top 12)")
        for tab, dimension in zip(st.tabs(list(names)), names, strict=True):
            with tab:
                part = dist[dist["dimension"] == dimension].dropna(subset=["share"])
                part = part.sort_values("share", ascending=False)
                show_chart(
                    hbar(
                        part[["bucket", "share"]],
                        "bucket",
                        "share",
                        value_title="Share of active loans",
                        fmt=".1%",
                        axis_format="%",
                    )
                )
        st.caption(
            "Letter codes (purpose P/N/C, channel B/C/R, occupancy P/I/S) are inferred, not from a dictionary."
        )

    roll = load_csv(f"{FREDDIE}/crt_roll_rates.csv")
    if not roll.empty:
        st.subheader("Month-to-month roll rates")
        roll = roll.assign(
            label=roll["share_of_from"].map(lambda v: "-" if pd.isna(v) else f"{v:.1%}")
        )
        base = alt.Chart(roll).encode(
            x=alt.X("to_status:N", sort=ROLL_TO, title="Next month", axis=alt.Axis(labelAngle=-25)),
            y=alt.Y("from_status:N", sort=ROLL_FROM, title="This month"),
        )
        heat = base.mark_rect(stroke="white", strokeWidth=2).encode(
            color=alt.Color(
                "share_of_from:Q",
                scale=alt.Scale(type="sqrt", domain=[0, 1], range=["#eaf1ff", "#0d366b"]),
                legend=None,
            ),
            tooltip=[
                "from_status:N",
                "to_status:N",
                alt.Tooltip("loans:Q", format=","),
                alt.Tooltip("share_of_from:Q", format=".2%"),
            ],
        )
        text = base.mark_text(fontSize=12).encode(
            text="label:N",
            color=alt.condition(
                alt.datum.share_of_from > 0.4, alt.value("white"), alt.value("#0b0b0b")
            ),
        )
        show_chart(
            alt.layer(heat, text).properties(height=270),
            roll[["from_status", "to_status", "loans", "share_of_from"]],
        )
        st.caption(
            "Of the active loans in each status this month (rows), the share in each status next month "
            "(columns), pooled over every consecutive pair of releases. It counts what happened, with "
            "no modelling. A 12-month default target and loss models are separate steps this profile "
            "does not take."
        )

    loss = load_csv(f"{FREDDIE}/crt_loss_fields.csv")
    if not loss.empty:
        st.subheader("How much loss information is there?")
        meta = profile["loss_fields"]
        exits = meta["non_voluntary_exit_rows"]
        st.markdown(
            f"Across **{meta['total_rows']:,} rows**, only **{exits:,}** belong to loans that left the "
            f"pool by a non-voluntary route (codes 03 / 09 / 96 / 98, {exits / meta['total_rows']:.2%}). "
            "The disposition and loss-looking columns are populated for a tiny share of rows:"
        )
        shown = (
            loss[loss["rows_populated"] > 0]
            .sort_values("rows_populated", ascending=False)
            .head(14)
            .copy()
        )
        shown["share_of_all_rows"] = shown["share_of_all_rows"].map(lambda v: f"{v:.3%}")
        shown["share_of_non_voluntary_exits"] = shown["share_of_non_voluntary_exits"].map(
            _share_text
        )
        shown["rows_populated"] = shown["rows_populated"].map(lambda v: f"{int(v):,}")
        shown["populated_on_non_voluntary_exits"] = shown["populated_on_non_voluntary_exits"].map(
            lambda v: f"{int(v):,}"
        )
        show_table(
            shown.rename(
                columns={
                    "column": "Column (by position)",
                    "rows_populated": "Rows populated",
                    "share_of_all_rows": "of all rows",
                    "populated_on_non_voluntary_exits": "On non-voluntary exits",
                    "share_of_non_voluntary_exits": "of those exits",
                }
            )
        )
        st.caption(
            "For LGD: realised loss can only be studied on this small resolved subset, and which "
            "column holds which cost is unverified. Treat any LGD/EAD work as exploratory."
        )

    catalogue = load_csv(f"{FREDDIE}/crt_columns.csv")
    if not catalogue.empty:
        with st.expander("All 90 columns: inferred meaning and confidence"):
            levels = st.multiselect(
                "Confidence", list(CONFIDENCE_MARK), default=["HIGH", "MEDIUM"], key="crt_conf"
            )
            shown = catalogue[catalogue["confidence"].isin(levels)].copy()
            shown["confidence"] = shown["confidence"].map(CONFIDENCE_MARK)
            shown["populated_share"] = shown["populated_share"].map(lambda v: f"{v:.1%}")
            show_table(
                shown[
                    [
                        "position",
                        "inferred_name",
                        "confidence",
                        "meaning",
                        "evidence",
                        "populated_share",
                        "top_values",
                    ]
                ].rename(
                    columns={
                        "position": "#",
                        "inferred_name": "Name",
                        "populated_share": "Populated",
                        "top_values": "Top values",
                    }
                ),
                column_config={
                    "meaning": st.column_config.TextColumn(width="large"),
                    "evidence": st.column_config.TextColumn(width="large"),
                },
            )
            st.caption(
                "HIGH = confirmed by a cross-check on the full data. Only HIGH columns drive the figures above."
            )


def section_decision() -> None:
    screen_scoring()
    with st.expander("Counterfactual scenarios"):
        screen_counterfactual()
    with st.expander("Audit trail"):
        screen_audit()


def section_evidence() -> None:
    screen_models()
    with st.expander("Calibration evidence"):
        screen_calibration()
    with st.expander("Threshold economics"):
        screen_threshold()


def section_responsible_ai() -> None:
    screen_explainability()
    with st.expander("Subgroup diagnostics"):
        screen_fairness()
    with st.expander("Governance evidence"):
        screen_governance()


def section_operations() -> None:
    screen_monitoring()
    with st.expander("Model registry"):
        screen_registry()
    with st.expander("Tuning record"):
        screen_tuning()
    with st.expander("Evidence analyst"):
        screen_analyst()


SCREENS = {
    "Overview": screen_overview,
    "Applicant decision": section_decision,
    "Model evidence": section_evidence,
    "Responsible AI": section_responsible_ai,
    "Operations": section_operations,
    "Freddie Mac data": screen_freddie,
}


def _slug(label: str) -> str:
    return label.lower().replace(" ", "-")


def main() -> None:
    st.markdown(_STYLE, unsafe_allow_html=True)
    sections = list(SCREENS)
    requested = st.query_params.get("section")
    default = next((s for s in sections if _slug(s) == requested), sections[0])

    with st.sidebar:
        st.markdown("### Credit Risk\nDecision Intelligence Platform")
        if api_online():
            st.markdown(":green[●] API online")
        else:
            st.markdown(":red[●] API offline — start it with `make api`")
        st.link_button("Open API docs", f"{API_URL}/docs", width="stretch")
        st.caption(
            "Every figure on every screen is read from a committed evidence file under "
            "`reports/`. This dashboard computes no metrics of its own."
        )

    st.title("Credit Risk Decision Intelligence")
    st.caption("Home Credit demonstration · PD scoring, calibration, policy and governance")
    st.warning(BANNER, icon="⚠️")

    choice = (
        st.segmented_control(
            "Section", sections, default=default, key="section", label_visibility="collapsed"
        )
        or default
    )
    st.query_params["section"] = _slug(choice)
    SCREENS[choice]()


main()
