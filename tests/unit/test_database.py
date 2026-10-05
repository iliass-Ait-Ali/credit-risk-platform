"""Operational database (Phase 18) and the review audit trail (Phase 19).

Every test runs against a throwaway SQLite file, so the suite never touches the
platform database and needs no services.
"""

from __future__ import annotations

import pytest
from database.models import PredictionEvent
from database.repository import (
    active_champion,
    audit_trail,
    init_database,
    payload_digest,
    promote_model,
    record_prediction,
    record_review,
    record_system_event,
    register_model,
    register_policy,
    session_scope,
    summary,
)


@pytest.fixture
def url(tmp_path):
    path = str(tmp_path / "test.db").replace("\\", "/")
    target = f"sqlite:///{path}"
    init_database(target, drop=True)
    return target


@pytest.fixture
def seeded(url):
    with session_scope(url) as session:
        model = register_model(
            session,
            name="lightgbm",
            version="abc123def456",
            stage="candidate",
            artifact_path="artifacts/models/lightgbm.joblib",
            artifact_sha256="a" * 64,
            feature_schema_version="gold-v1",
            test_roc_auc=0.7854,
        )
        policy = register_policy(
            session,
            version="policy-v1",
            review_threshold=0.083,
            decline_threshold=0.166,
            bands=[{"band": "LOW", "upper_exclusive": 0.0415}],
        )
        return url, model.id, policy.id


class TestRegistration:
    def test_registering_twice_updates_rather_than_duplicates(self, url):
        with session_scope(url) as session:
            first = register_model(
                session,
                name="lightgbm",
                version="v1",
                artifact_path="a",
                artifact_sha256="b" * 64,
                feature_schema_version="gold-v1",
                test_roc_auc=0.70,
            )
            first_id = first.id
        with session_scope(url) as session:
            second = register_model(
                session,
                name="lightgbm",
                version="v1",
                artifact_path="a",
                artifact_sha256="b" * 64,
                feature_schema_version="gold-v1",
                test_roc_auc=0.79,
            )
            assert second.id == first_id
            assert second.test_roc_auc == 0.79

    def test_promotion_retires_the_incumbent_champion(self, url):
        """Two champions would make the serving path ambiguous."""
        with session_scope(url) as session:
            first = register_model(
                session,
                name="a",
                version="1",
                artifact_path="x",
                artifact_sha256="c" * 64,
                feature_schema_version="gold-v1",
            )
            second = register_model(
                session,
                name="b",
                version="1",
                artifact_path="y",
                artifact_sha256="d" * 64,
                feature_schema_version="gold-v1",
            )
            promote_model(session, first.id, "champion")
            promote_model(session, second.id, "champion")
        with session_scope(url) as session:
            champion = active_champion(session)
            assert champion is not None and champion.name == "b"

    def test_unknown_stage_is_rejected(self, seeded):
        url, model_id, _ = seeded
        with session_scope(url) as session, pytest.raises(ValueError, match="unknown stage"):
            promote_model(session, model_id, "deployed-ish")

    def test_promoting_a_missing_model_raises(self, url):
        with session_scope(url) as session, pytest.raises(LookupError):
            promote_model(session, "does-not-exist", "champion")


class TestPredictionAudit:
    def test_prediction_links_to_model_and_policy(self, seeded):
        url, model_id, policy_id = seeded
        with session_scope(url) as session:
            record_prediction(
                session,
                prediction_id="p1",
                applicant_id=100001,
                risk_probability=0.12,
                risk_band="HIGH",
                simulated_decision="MANUAL_REVIEW",
                model_version_id=model_id,
                policy_version_id=policy_id,
                feature_schema_version="gold-v1",
                payload_sha256=payload_digest({"AMT_CREDIT": 1.0}),
            )
        with session_scope(url) as session:
            event = session.get(PredictionEvent, "p1")
            assert event is not None
            assert event.model.name == "lightgbm"
            assert event.policy.version == "policy-v1"

    def test_payload_digest_is_stable_and_order_independent(self):
        assert payload_digest({"a": 1, "b": 2}) == payload_digest({"b": 2, "a": 1})
        assert payload_digest({"a": 1}) != payload_digest({"a": 2})

    def test_explanation_is_stored_when_served(self, seeded):
        url, model_id, policy_id = seeded
        with session_scope(url) as session:
            record_prediction(
                session,
                prediction_id="p2",
                applicant_id=1,
                risk_probability=0.2,
                risk_band="VERY_HIGH",
                simulated_decision="DECLINE",
                model_version_id=model_id,
                policy_version_id=policy_id,
                feature_schema_version="gold-v1",
                payload_sha256="e" * 64,
                explanation={
                    "risk_increasing": [{"feature": "EXT_SOURCE_MEAN", "reason": "weak"}],
                    "risk_reducing": [],
                },
            )
        with session_scope(url) as session:
            event = session.get(PredictionEvent, "p2")
            assert event.explanation is not None
            assert event.explanation.risk_increasing[0]["feature"] == "EXT_SOURCE_MEAN"


class TestHumanReview:
    @pytest.fixture
    def with_prediction(self, seeded):
        url, model_id, policy_id = seeded
        with session_scope(url) as session:
            record_prediction(
                session,
                prediction_id="p1",
                applicant_id=1,
                risk_probability=0.12,
                risk_band="HIGH",
                simulated_decision="MANUAL_REVIEW",
                model_version_id=model_id,
                policy_version_id=policy_id,
                feature_schema_version="gold-v1",
                payload_sha256="f" * 64,
            )
        return url

    def test_override_is_flagged_and_captures_both_decisions(self, with_prediction):
        with session_scope(with_prediction) as session:
            review = record_review(
                session,
                prediction_id="p1",
                reviewer="analyst@demo",
                new_decision="ACCEPT",
                reason="income verified against payslips",
            )
            assert review.is_override is True
            assert review.previous_decision == "MANUAL_REVIEW"
            assert review.new_decision == "ACCEPT"

    def test_confirmation_is_not_an_override(self, with_prediction):
        with session_scope(with_prediction) as session:
            review = record_review(
                session,
                prediction_id="p1",
                reviewer="analyst@demo",
                new_decision="MANUAL_REVIEW",
                reason="agree with the model, escalating to underwriting",
            )
            assert review.is_override is False

    def test_a_review_without_a_reason_is_rejected(self, with_prediction):
        """An unexplained override is what the audit trail exists to prevent."""
        with session_scope(with_prediction) as session, pytest.raises(
            ValueError, match="must record a reason"
        ):
            record_review(
                session,
                prediction_id="p1",
                reviewer="analyst@demo",
                new_decision="ACCEPT",
                reason="   ",
            )

    def test_double_review_is_rejected(self, with_prediction):
        with session_scope(with_prediction) as session:
            record_review(
                session,
                prediction_id="p1",
                reviewer="a@demo",
                new_decision="ACCEPT",
                reason="first review with an adequate reason",
            )
        with session_scope(with_prediction) as session, pytest.raises(
            ValueError, match="already been reviewed"
        ):
            record_review(
                session,
                prediction_id="p1",
                reviewer="b@demo",
                new_decision="DECLINE",
                reason="second review with an adequate reason",
            )

    def test_reviewing_an_unknown_prediction_raises(self, with_prediction):
        with session_scope(with_prediction) as session, pytest.raises(LookupError):
            record_review(
                session,
                prediction_id="nope",
                reviewer="a@demo",
                new_decision="ACCEPT",
                reason="a perfectly adequate reason",
            )


class TestReads:
    def test_audit_trail_reports_the_final_decision(self, seeded):
        url, model_id, policy_id = seeded
        with session_scope(url) as session:
            record_prediction(
                session,
                prediction_id="p1",
                applicant_id=7,
                risk_probability=0.3,
                risk_band="VERY_HIGH",
                simulated_decision="DECLINE",
                model_version_id=model_id,
                policy_version_id=policy_id,
                feature_schema_version="gold-v1",
                payload_sha256="0" * 64,
            )
            record_review(
                session,
                prediction_id="p1",
                reviewer="analyst@demo",
                new_decision="MANUAL_REVIEW",
                reason="borderline; sending to underwriting for a second look",
            )
        with session_scope(url) as session:
            trail = audit_trail(session)
            assert trail[0]["final_decision"] == "MANUAL_REVIEW"
            assert trail[0]["overridden"] is True
            assert trail[0]["model"] == "lightgbm:abc123def456"

    def test_summary_counts_overrides(self, seeded):
        url, model_id, policy_id = seeded
        with session_scope(url) as session:
            for i in range(3):
                record_prediction(
                    session,
                    prediction_id=f"p{i}",
                    applicant_id=i,
                    risk_probability=0.1 * (i + 1),
                    risk_band="HIGH",
                    simulated_decision="MANUAL_REVIEW",
                    model_version_id=model_id,
                    policy_version_id=policy_id,
                    feature_schema_version="gold-v1",
                    payload_sha256=f"{i}" * 64,
                )
            record_review(
                session,
                prediction_id="p0",
                reviewer="a@demo",
                new_decision="ACCEPT",
                reason="documentation checked and accepted",
            )
        with session_scope(url) as session:
            counts = summary(session)
            assert counts["predictions"] == 3
            assert counts["reviews"] == 1
            assert counts["overrides"] == 1
            assert counts["override_rate"] == pytest.approx(1.0)

    def test_system_events_are_recorded(self, url):
        with session_scope(url) as session:
            event = record_system_event(session, "startup", "service loaded", detail="x")
            assert event.kind == "startup"
            assert event.severity == "info"


class TestJsonSafety:
    """Postgres JSON rejects ``Infinity``; the open-ended top band must still persist."""

    def test_non_finite_floats_serialise_as_null(self):
        from database.repository import _json_serializer

        assert _json_serializer({"upper": float("inf"), "x": [float("nan"), 1.5]}) == (
            '{"upper": null, "x": [null, 1.5]}'
        )

    def test_policy_with_open_top_band_round_trips(self, url):
        bands = [{"band": "LOW", "upper_exclusive": 0.1}, {"band": "HIGH", "upper_exclusive": float("inf")}]
        with session_scope(url) as session:
            record = register_policy(
                session,
                version="policy-inf",
                review_threshold=0.1,
                decline_threshold=0.2,
                bands=bands,
                cost_matrix=None,
                active=True,
                notes="",
            )
            policy_id = record.id
        with session_scope(url) as session:
            from database.models import PolicyVersion

            stored = session.get(PolicyVersion, policy_id)
            assert stored.bands[1]["upper_exclusive"] is None
