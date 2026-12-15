"""The CrediFlow customer journey end to end, against a throwaway database."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from api import portal
from api.main import app
from credit_risk.lending import form_model as fm
from credit_risk.lending.form_model import FormScore
from database.models import HumanReview, ModelVersion, PredictionEvent
from database.portal_models import PortalUser
from database.repository import init_database, session_scope
from fastapi.testclient import TestClient
from sqlalchemy import func, select

HEADERS = {"X-CrediFlow-Client": "web"}
APPROVE_MEDIUM = FormScore(0.09, "MEDIUM", "ACCEPT", (), "testmodel0001", fm.POLICY_VERSION)
SEND_TO_REVIEW = FormScore(0.2, "HIGH", "MANUAL_REVIEW", (), "testmodel0001", fm.POLICY_VERSION)


@pytest.fixture(scope="module")
def model() -> fm.FormRiskModel:
    """A small real model fitted on synthetic data: fast, deterministic, no gold table."""
    rng = np.random.default_rng(0)
    n = 8_000
    frame = pd.DataFrame(
        {
            "CREDIT_INCOME_RATIO": rng.gamma(3, 1.2, n),
            "ANNUITY_INCOME_RATIO": rng.beta(2, 8, n),
            "EMPLOYED_YEARS": rng.gamma(2, 3, n),
            "NAME_INCOME_TYPE": rng.choice(list(fm.INCOME_TYPES), n),
        }
    )
    logit = -2.6 + 1.5 * frame["ANNUITY_INCOME_RATIO"] - 0.08 * frame["EMPLOYED_YEARS"]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    x = fm.to_frame(frame.to_dict("records"))
    bundle = fm.fit((x[:5000], y[:5000]), (x[5000:], y[5000:]))
    manifest = {
        "version": "testmodel0001",
        "artifact": "test.joblib",
        "artifact_sha256": "0" * 64,
        "training_rows": 5000,
    }
    return fm.FormRiskModel(bundle, manifest)


@pytest.fixture()
def client(tmp_path, monkeypatch, model) -> TestClient:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'portal.db').as_posix()}")
    monkeypatch.delenv("CREDIFLOW_ADMIN_KEY", raising=False)
    init_database()
    monkeypatch.setitem(portal.PORTAL_STATE, "model", model)
    monkeypatch.setattr(model, "score", lambda features: APPROVE_MEDIUM)
    return TestClient(app, headers=HEADERS)


def sign_up(client: TestClient, email="youssef@example.com", name="Youssef Amrani"):
    response = client.post(
        "/v1/auth/register", json={"email": email, "password": "correct-horse", "full_name": name}
    )
    assert response.status_code == 201, response.text
    return response.json()


def body(request_id="req-00000001", amount=200_000, term=60, income=18_000, **fin):
    return {
        "client_request_id": request_id,
        "personal": {
            "full_name": "Youssef Amrani",
            "birth_date": "1992-05-14",
            "cin": "AB123456",
            "phone": "+212 6 12 34 56 78",
            "email": "youssef@example.com",
        },
        "financial": {
            "marital_status": "Single",
            "dependents": 1,
            "employment_status": "Salaried Employee",
            "job_title": "Engineer",
            "employer_name": "Tech Solutions SARL",
            "employment_years": 4,
            "monthly_income": income,
            "additional_income": 0,
            **fin,
        },
        "loan": {"purpose": "Personal Loan", "amount": amount, "term_months": term},
    }


def approved_application(client: TestClient, **kw) -> dict:
    response = client.post("/v1/applications", json=body(**kw))
    assert response.status_code == 200, response.text
    return response.json()


def test_schema_is_created_on_a_database_that_predates_the_portal(tmp_path, monkeypatch, model):
    """First start on an empty/old database must not fail with 'no such table'."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'fresh.db').as_posix()}")
    monkeypatch.setitem(portal.PORTAL_STATE, "model", model)
    monkeypatch.setattr(model, "score", lambda features: APPROVE_MEDIUM)
    fresh = TestClient(app, headers=HEADERS)
    portal.ensure_schema()
    portal.ensure_schema()  # idempotent
    assert sign_up(fresh)["email"] == "youssef@example.com"
    assert fresh.post("/v1/applications", json=body()).json()["status"] == "approved"


# ------------------------------------------------------------------ accounts ----


def test_register_login_logout_cycle(client):
    user = sign_up(client)
    assert user["email"] == "youssef@example.com"
    assert client.get("/v1/me").json()["full_name"] == "Youssef Amrani"
    assert client.post("/v1/auth/logout").status_code == 204
    assert client.get("/v1/me").status_code == 401
    assert (
        client.post(
            "/v1/auth/login", json={"email": "YOUSSEF@example.com", "password": "correct-horse"}
        ).status_code
        == 200
    )
    assert client.get("/v1/me").status_code == 200


def test_password_is_hashed_and_never_returned(client):
    user = sign_up(client)
    assert "password" not in str(user).lower()
    with session_scope() as db:
        stored = db.scalar(select(PortalUser.password_hash))
    assert stored.startswith("scrypt$") and "correct-horse" not in stored


def test_duplicate_and_weak_registration_are_rejected(client):
    sign_up(client)
    again = client.post(
        "/v1/auth/register",
        json={"email": "youssef@example.com", "password": "another-pass", "full_name": "Y Amrani"},
    )
    assert again.status_code == 409
    weak = client.post(
        "/v1/auth/register",
        json={"email": "b@example.com", "password": "short", "full_name": "Bob Builder"},
    )
    assert weak.status_code == 422


def test_login_errors_do_not_reveal_which_emails_exist(client):
    sign_up(client)
    unknown = client.post("/v1/auth/login", json={"email": "no@one.com", "password": "whatever1"})
    wrong = client.post(
        "/v1/auth/login", json={"email": "youssef@example.com", "password": "bad-pass1"}
    )
    assert unknown.status_code == wrong.status_code == 401
    assert unknown.json() == wrong.json()


def test_five_failures_lock_the_account(client):
    sign_up(client)
    client.post("/v1/auth/logout")
    for _ in range(5):
        assert (
            client.post(
                "/v1/auth/login", json={"email": "youssef@example.com", "password": "bad-pass1"}
            ).status_code
            == 401
        )
    locked = client.post(
        "/v1/auth/login", json={"email": "youssef@example.com", "password": "correct-horse"}
    )
    assert locked.status_code == 429


def test_state_changing_requests_need_the_client_header(client):
    bare = TestClient(app)  # no X-CrediFlow-Client header
    assert bare.post("/v1/auth/login", json={"email": "a@b.co", "password": "x"}).status_code == 403
    assert bare.get("/v1/config").status_code == 200  # reads are fine


def test_session_cookie_is_httponly_and_samesite(client):
    response = client.post(
        "/v1/auth/register",
        json={"email": "c@example.com", "password": "correct-horse", "full_name": "Cara Dune"},
    )
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie


# ------------------------------------------------------------------- public ----


def test_public_config_and_quote(client):
    config = client.get("/v1/config").json()
    assert config["terms"] == [12, 24, 36, 48, 60] and config["currency"] == "MAD"
    assert "Demonstration only" in config["disclaimer"]
    quote = client.get("/v1/quote", params={"amount": 200_000, "term_months": 60}).json()
    assert quote["monthly_payment_cents"] == 429_878
    assert quote["total_repayable_cents"] == 429_878 * 60
    assert client.get("/v1/quote", params={"amount": 200_000, "term_months": 7}).status_code == 422
    assert client.get("/v1/quote", params={"amount": 5, "term_months": 12}).status_code == 422


# ------------------------------------------------------------- applications ----


def test_requires_sign_in(client):
    assert client.post("/v1/applications", json=body()).status_code == 401
    assert client.get("/v1/applications").status_code == 401


def test_affordable_application_is_approved_and_priced(client):
    sign_up(client)
    application = approved_application(client)
    assert application["status"] == "approved"
    assert application["rate_bp"] == 1050  # MEDIUM band
    assert application["monthly_payment_cents"] == 429_878
    assert application["reasons"] == []
    assert application["applicant"]["cin_hint"] == "•••456"
    assert application["offer_expires_at"] is not None
    assert "simulation" in application["disclaimer"].lower()


def test_unaffordable_application_is_declined_with_actionable_reasons(client):
    sign_up(client)
    application = approved_application(client, amount=400_000, income=5_000)
    assert application["status"] == "declined"
    titles = [reason["title"] for reason in application["reasons"]]
    assert "Insufficient income relative to requested amount" in titles
    assert application["rate_bp"] is None and application["monthly_payment_cents"] is None
    assert "Apply with a lower loan amount" in application["next_steps"]
    assert (
        application["max_affordable_amount"] is None
        or application["max_affordable_amount"] < 400_000
    )


def test_declined_application_never_reached_the_model(client, model, monkeypatch):
    sign_up(client)

    def boom(features):
        raise AssertionError("the model must not be consulted after a rule decline")

    monkeypatch.setattr(model, "score", boom)
    assert approved_application(client, amount=400_000, income=5_000)["status"] == "declined"


def test_submitting_twice_is_one_application(client):
    sign_up(client)
    first = approved_application(client, request_id="same-request-id")
    second = approved_application(client, request_id="same-request-id")
    assert first["id"] == second["id"]
    assert len(client.get("/v1/applications").json()) == 1


def test_invalid_payloads_are_422_not_a_decision(client):
    sign_up(client)
    bad = body()
    bad["personal"]["cin"] = "12"
    bad["personal"]["phone"] = "0612"
    bad["loan"]["term_months"] = 7
    bad["financial"]["monthly_income"] = 0
    response = client.post("/v1/applications", json=bad)
    assert response.status_code == 422
    fields = {".".join(map(str, e["loc"][1:])) for e in response.json()["detail"]}
    assert {
        "personal.cin",
        "personal.phone",
        "loan.term_months",
        "financial.monthly_income",
    } <= fields


def test_minors_cannot_apply(client):
    sign_up(client)
    minor = body()
    minor["personal"]["birth_date"] = "2015-01-01"
    assert client.post("/v1/applications", json=minor).status_code == 422


def test_other_customers_cannot_read_my_application_or_loan(client):
    sign_up(client)
    application = approved_application(client)
    client.post("/v1/auth/logout")
    sign_up(client, email="intruder@example.com", name="Mallory Intruder")
    assert client.get(f"/v1/applications/{application['id']}").status_code == 404
    assert (
        client.post(
            f"/v1/applications/{application['id']}/accept",
            json={"signature_name": "Youssef Amrani", "agree": True},
        ).status_code
        == 404
    )
    assert client.get("/v1/applications").json() == []


def test_decision_is_recorded_in_the_platform_audit_trail(client):
    sign_up(client)
    approved_application(client)
    with session_scope() as db:
        events = db.scalars(select(PredictionEvent)).all()
        models = db.scalars(select(ModelVersion)).all()
    assert len(events) == 1 and events[0].source == "portal"
    assert events[0].simulated_decision == "ACCEPT"
    assert [m.name for m in models] == [fm.MODEL_NAME]
    assert models[0].stage == "challenger"  # must never displace the V1 champion


def test_offer_expires(client, monkeypatch):
    sign_up(client)
    application = approved_application(client)
    later = portal.now() + timedelta(days=31)
    monkeypatch.setattr(portal, "now", lambda: later)
    assert client.get(f"/v1/applications/{application['id']}").json()["status"] == "expired"
    response = client.post(
        f"/v1/applications/{application['id']}/accept",
        json={"signature_name": "Youssef Amrani", "agree": True},
    )
    assert response.status_code == 409


# ----------------------------------------------------------- loan lifecycle ----


def sign(client, application, name="Youssef Amrani", day=15):
    return client.post(
        f"/v1/applications/{application['id']}/accept",
        json={"signature_name": name, "agree": True, "payment_day": day},
    )


def test_signing_creates_an_exact_schedule(client):
    sign_up(client)
    application = approved_application(client)
    assert sign(client, application, name="Someone Else").status_code == 422
    response = sign(client, application, name="  youssef   AMRANI ")
    assert response.status_code == 201, response.text
    loan = response.json()
    assert loan["status"] == "active" and loan["payment_day"] == 15
    assert len(loan["installments"]) == 60
    assert sum(row["principal_cents"] for row in loan["installments"]) == 20_000_000
    assert loan["installments"][-1]["balance_after_cents"] == 0
    assert loan["repaid_installments"] == 0 and loan["remaining_installments"] == 60
    assert sum(1 for row in loan["installments"] if row["payable"]) == 1
    assert client.get(f"/v1/applications/{application['id']}").json()["status"] == "accepted"
    assert sign(client, application).status_code == 409  # cannot sign twice


def test_instalments_are_paid_strictly_in_order(client):
    sign_up(client)
    loan = sign(client, approved_application(client)).json()
    out_of_order = client.post(f"/v1/loans/{loan['id']}/payments", json={"installment_number": 2})
    assert out_of_order.status_code == 409
    paid = client.post(f"/v1/loans/{loan['id']}/payments", json={"installment_number": 1}).json()
    assert paid["repaid_installments"] == 1 and paid["remaining_installments"] == 59
    assert paid["repaid_cents"] == loan["installments"][0]["amount_cents"]
    assert paid["next_installment_number"] == 2
    again = client.post(f"/v1/loans/{loan['id']}/payments", json={"installment_number": 1})
    assert again.status_code == 409


def test_paying_everything_closes_the_loan(client):
    sign_up(client)
    loan = approved_application(client, amount=10_000, term=12)
    loan = sign(client, loan).json()
    for number in range(1, 13):
        result = client.post(
            f"/v1/loans/{loan['id']}/payments", json={"installment_number": number}
        )
        assert result.status_code == 200
    final = result.json()
    assert final["status"] == "closed" and final["remaining_cents"] == 0
    assert final["repaid_cents"] == sum(r["amount_cents"] for r in final["installments"])
    assert client.post(
        f"/v1/loans/{loan['id']}/payments", json={"installment_number": 13}
    ).status_code in (409, 422)


def test_changing_the_payment_day_moves_only_unpaid_instalments(client):
    sign_up(client)
    loan = sign(client, approved_application(client)).json()
    client.post(f"/v1/loans/{loan['id']}/payments", json={"installment_number": 1})
    moved = client.post(f"/v1/loans/{loan['id']}/payment-day", json={"day": 5}).json()
    paid, unpaid = moved["installments"][0], moved["installments"][1:]
    assert paid["due_date"] == loan["installments"][0]["due_date"]
    assert {row["due_date"][8:10] for row in unpaid} == {"05"}
    assert moved["payment_day"] == 5
    dates = [row["due_date"] for row in unpaid]
    assert dates == sorted(dates)
    assert client.post(f"/v1/loans/{loan['id']}/payment-day", json={"day": 31}).status_code == 422


def test_notifications_reflect_real_records(client):
    sign_up(client)
    assert client.get("/v1/notifications").json() == []
    approved_application(client)
    kinds = [n["kind"] for n in client.get("/v1/notifications").json()]
    assert kinds == ["decision"]


# --------------------------------------------------------------- review queue ----


def test_review_queue_is_closed_without_an_admin_key(client):
    assert client.get("/v1/admin/applications").status_code == 404


def test_manual_review_round_trip(client, model, monkeypatch):
    monkeypatch.setenv("CREDIFLOW_ADMIN_KEY", "s3cret-key")
    monkeypatch.setattr(model, "score", lambda features: SEND_TO_REVIEW)
    sign_up(client)
    application = approved_application(client)
    assert application["status"] == "in_review"
    assert (
        application["rate_bp"] is None and application["reasons"] == []
    )  # model reasons stay internal

    assert client.get("/v1/admin/applications").status_code == 403
    admin = {"X-Admin-Key": "s3cret-key"}
    queue = client.get("/v1/admin/applications", headers=admin).json()
    assert [q["id"] for q in queue] == [application["id"]]

    resolve = client.post(
        f"/v1/admin/applications/{application['id']}/resolve",
        headers=admin,
        json={"decision": "approve", "reviewer": "r.officer", "note": "income documents verified"},
    )
    assert resolve.status_code == 200
    reviewed = client.get(f"/v1/applications/{application['id']}").json()
    assert reviewed["status"] == "approved" and reviewed["rate_bp"] == 1250
    with session_scope() as db:
        assert db.scalar(select(func.count()).select_from(HumanReview)) == 1
    again = client.post(
        f"/v1/admin/applications/{application['id']}/resolve",
        headers=admin,
        json={"decision": "decline", "reviewer": "r.officer", "note": "second opinion"},
    )
    assert again.status_code == 409


def test_manual_review_decline_gives_the_customer_a_clear_message(client, model, monkeypatch):
    monkeypatch.setenv("CREDIFLOW_ADMIN_KEY", "s3cret-key")
    monkeypatch.setattr(model, "score", lambda features: SEND_TO_REVIEW)
    sign_up(client)
    application = approved_application(client)
    client.post(
        f"/v1/admin/applications/{application['id']}/resolve",
        headers={"X-Admin-Key": "s3cret-key"},
        json={"decision": "decline", "reviewer": "r.officer", "note": "documents inconsistent"},
    )
    result = client.get(f"/v1/applications/{application['id']}").json()
    assert result["status"] == "declined"
    assert result["reasons"][0]["code"] == "REVIEW_DECLINE"


def test_real_model_scoring_path_end_to_end(client, model, monkeypatch):
    """No stubbing: the synthetic model's own band decides."""
    monkeypatch.delattr(model, "score")  # remove the instance stub; the class method returns
    sign_up(client)
    result = approved_application(client)
    assert result["status"] in {"approved", "in_review"}
    with session_scope() as db:
        event = db.scalar(select(PredictionEvent))
    assert event is not None and 0.0 <= event.risk_probability <= 1.0
