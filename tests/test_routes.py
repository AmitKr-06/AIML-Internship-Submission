"""
Tests for the claim, assessment and decision routes. The real models load once for the whole module (about 20 seconds);
the database is in memory and the upload folder is temporary (see conftest.py).

Authentication: every request carries a real JWT bearer token for a test user stored in the isolated SQLite database.
Identity and audit actors come only from the authenticated database user, never from a request header.
"""
import io
from datetime import timedelta
from typing import get_args

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select

from api.db.models import (REVIEW_DECISIONS, AuditLog, ClaimImage, ClaimFraudProfile, FraudScreening,)
from api.main import app
from api.schemas import ReviewIn
from src.constants import ALL_OUTCOMES, DATA_DIR

CARDD_TEST = DATA_DIR / "processed" / "cardd_yolo" / "images" / "test"

# Filled with bearer-token headers and database user ids by the client fixture below.
ADMIN: dict = {}
ADJUSTER: dict = {}
REVIEWER: dict = {}
VIEWER: dict = {}
USER_IDS: dict = {}


@pytest.fixture(scope="module")
def client(seed_users):
    with TestClient(app) as test_client:
        user_ids, headers = seed_users(test_client.app.state.session_factory)
        USER_IDS.update(user_ids)
        ADMIN.update(headers["admin"])
        ADJUSTER.update(headers["adjuster"])
        REVIEWER.update(headers["reviewer"])
        VIEWER.update(headers["viewer"])
        INACTIVE_HEADERS.update(headers["inactive"])
        yield test_client


INACTIVE_HEADERS: dict = {}


# Bytes of a real CarDD photo, or a skip when the data is not on this machine.
def _photo(index: int = 0):
    files = sorted(CARDD_TEST.glob("*.jpg"))
    if len(files) <= index:
        pytest.skip("CarDD images not available")
    return files[index].name, files[index].read_bytes()


def _new_claim(client, number):
    response = client.post(
        "/api/v1/claims",
        json={
            "claim_number": number,
            "customer_reference": f"CUST-{number}",
        },
        headers=ADJUSTER,
    )
    assert response.status_code == 201
    return response.json()["claim_id"]


def _upload(client, claim_id, name, data):
    return client.post(f"/api/v1/claims/{claim_id}/images", files={"file": (name, data, "image/jpeg")}, headers=ADJUSTER)


def test_review_decisions_match_the_database():
    assert set(get_args(ReviewIn.model_fields["decision"].annotation)) == set(REVIEW_DECISIONS)


def test_create_and_read_claim(client):
    claim_id = _new_claim(client, "T-001")
    assert client.get(f"/api/v1/claims/{claim_id}", headers=ADJUSTER).json()["claim_number"] == "T-001"
    assert client.post("/api/v1/claims", json={"claim_number": "T-001"}, headers=ADJUSTER).status_code == 409
    assert client.post("/api/v1/claims", json={"claim_number": "T-002"}).status_code == 401       # no bearer token
    assert client.get("/api/v1/claims/unknown", headers=ADJUSTER).status_code == 404


def test_image_upload_rules(client):
    claim_id = _new_claim(client, "T-010")
    name, data = _photo()
    first = _upload(client, claim_id, name, data)
    assert first.status_code == 201 and len(first.json()["sha256"]) == 64 and "storage_path" not in first.json()
    assert _upload(client, claim_id, name, data).status_code == 409                                # same file again
    tiny = io.BytesIO()
    Image.new("RGB", (10, 10), (120, 120, 120)).save(tiny, "PNG")
    refused = _upload(client, claim_id, "tiny.png", tiny.getvalue())
    assert refused.status_code == 422 and refused.json()["detail"]["reason_code"] == "too_small"
    assert _upload(client, "unknown", name, data).status_code == 404
    assert len(client.get(f"/api/v1/claims/{claim_id}", headers=ADJUSTER).json()["images"]) == 1


def test_assess_keeps_history_newest_first(client):
    claim_id = _new_claim(client, "T-020")
    assert client.post(f"/api/v1/claims/{claim_id}/assess", headers=ADJUSTER).status_code == 404   # no image yet
    name, data = _photo()
    _upload(client, claim_id, name, data)

    first = client.post(f"/api/v1/claims/{claim_id}/assess", headers=ADJUSTER)
    assert first.status_code == 200
    assert first.json()["result"]["gate"]["outcome"] in ALL_OUTCOMES
    assert first.json()["result"]["decision"] == "advisory_only" and first.json()["result"]["image"] == name
    second = client.post(f"/api/v1/claims/{claim_id}/assess", headers=ADJUSTER)

    history = client.get(f"/api/v1/claims/{claim_id}/assessments", headers=ADJUSTER).json()
    assert [h["assessment_id"] for h in history] == [second.json()["assessment_id"], first.json()["assessment_id"]]
    assert client.get(f"/api/v1/claims/{claim_id}/assessment", headers=ADJUSTER).json()["assessment_id"] == second.json()["assessment_id"]
    assert client.get(f"/api/v1/assessments/{first.json()['assessment_id']}", headers=ADJUSTER).status_code == 200


def test_an_image_of_another_claim_is_refused(client):
    claim_a, claim_b = _new_claim(client, "T-030"), _new_claim(client, "T-031")
    name, data = _photo()
    image_id = _upload(client, claim_a, name, data).json()["image_id"]
    response = client.post(f"/api/v1/claims/{claim_b}/assess", json={"image_id": image_id}, headers=ADJUSTER)
    assert response.status_code == 404


def test_review_flow_and_audit_trail(client):
    claim_id = _new_claim(client, "T-040")
    name, data = _photo()
    image_id = _upload(client, claim_id, name, data).json()["image_id"]
    assessment = client.post(f"/api/v1/claims/{claim_id}/assess", headers=ADJUSTER).json()
    assessment_id = assessment["assessment_id"]
    review_url = f"/api/v1/assessments/{assessment_id}/review"

    reviewer = REVIEWER
    assert client.post(review_url, json={"decision": "approved"}, headers=reviewer).status_code == 422        # not an allowed decision
    assert client.post(review_url, json={"decision": "approve", "override_severity": "severe"}, headers=reviewer).status_code == 422   # no reason
    assert client.post(review_url, json={"decision": "approve", "override_cost_low_inr": 9, "override_cost_high_inr": 1,
                                         "override_reason": "x"}, headers=reviewer).status_code == 422       # low above high
    assert client.post("/api/v1/assessments/unknown/review", json={"decision": "approve"}, headers=reviewer).status_code == 404

    done = client.post(review_url, json={"decision": "escalate", "override_severity": "severe",
                                         "override_reason": "frame damage visible"}, headers=reviewer)
    assert done.status_code == 201 and done.json()["reviewer_id"] == USER_IDS["reviewer"]
    assert len(client.get(f"/api/v1/assessments/{assessment_id}/reviews", headers=ADJUSTER).json()) == 1
    assert client.get(f"/api/v1/assessments/{assessment_id}", headers=ADJUSTER).json()["result"] == assessment["result"]   # model output unchanged

    with client.app.state.session_factory() as db:
        rows = db.scalars(select(AuditLog).where(AuditLog.entity_id.in_([claim_id, image_id, assessment_id]))
                          .order_by(AuditLog.audit_id)).all()
    adjuster_id, reviewer_id = USER_IDS["adjuster"], USER_IDS["reviewer"]
    assert [(r.actor, r.action) for r in rows] == [(adjuster_id, "claim_created"), (adjuster_id, "image_uploaded"),
                                                  (adjuster_id, "assessment_created"), (reviewer_id, "review_added")]


def test_reused_photos_are_signalled_across_claims(client):
    name, data = _photo()
    claim_a, claim_b, claim_c = _new_claim(client, "T-050"), _new_claim(client, "T-051"), _new_claim(client, "T-052")
    _upload(client, claim_a, name, data)

    signals = lambda claim_id: client.get(f"/api/v1/claims/{claim_id}/fraud-signals", headers=ADJUSTER)
    assert signals(claim_c).json()["status"] == "insufficient_information"          # no images yet
    _upload(client, claim_b, name, data)                                            # the identical file
    result = signals(claim_b).json()
    assert result["status"] == "review_required" and result["signals"][0]["rule"] == "exact_duplicate_image"
    assert "not a fraud probability" in result["note"]

    resaved = io.BytesIO()
    Image.open(io.BytesIO(data)).convert("RGB").save(resaved, "JPEG", quality=60)    # same picture, different file
    _upload(client, claim_c, "resaved.jpg", resaved.getvalue())
    rules = {s["rule"] for s in signals(claim_c).json()["signals"]}
    assert "near_duplicate_image" in rules
    assert client.get("/api/v1/claims/unknown/fraud-signals", headers=ADJUSTER).status_code == 404


def test_stored_image_is_served_only_through_its_claim(client):
    name, data = _photo()
    claim_a, claim_b = _new_claim(client, "T-070"), _new_claim(client, "T-071")
    first = _upload(client, claim_a, name, data).json()
    served = client.get(f"/api/v1/claims/{claim_a}/images/{first['image_id']}/file", headers=ADJUSTER)
    assert served.status_code == 200 and served.content == data
    assert served.headers["content-type"] == "image/jpeg" and served.headers["x-content-type-options"] == "nosniff"
    assert client.get(f"/api/v1/claims/{claim_b}/images/{first['image_id']}/file", headers=ADJUSTER).status_code == 404     # another claim's image
    assert client.get(f"/api/v1/claims/{claim_a}/images/unknown/file", headers=ADJUSTER).status_code == 404
    with client.app.state.session_factory() as db:                          # stored relative, so the upload folder can move
        assert db.get(ClaimImage, first["image_id"]).storage_path == f"{claim_a}/{first['sha256']}.jpg"


FRAUD_METADATA = {
    "Month": "Dec",
    "WeekOfMonth": 2,
    "Make": "Honda",
    "Fault": "Policy Holder",
    "PolicyType": "Sedan - Collision",
    "Deductible": "300",
    "AgeOfPolicyHolder": "31 to 35",
    "AddressChange_Claim": "no change",
    "AgeOfVehicle": "3 years",
}


def test_fraud_screening_runs_model_and_preserves_history(client):
    claim_id = _new_claim(client, "T-FRAUD-001")
    url = f"/api/v1/claims/{claim_id}/fraud-screenings"

    first = client.post(url, json=FRAUD_METADATA, headers=ADJUSTER)

    assert first.status_code == 201, first.text

    result = first.json()
    assert result["claim_id"] == claim_id
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["priority_band"] in {"LOW", "MEDIUM", "HIGH"}
    assert result["automatic_rejection"] is False
    assert result["human_review_required"] is True
    assert result["dataset_period"] == "1994-1996"
    assert result["decision_threshold"] == pytest.approx(0.10)

    first_id = result["screening_id"]

    # A second run creates a new immutable screening.
    second = client.post(url, json=FRAUD_METADATA, headers=ADJUSTER)
    assert second.status_code == 201, second.text

    second_id = second.json()["screening_id"]
    assert second_id != first_id

    history = client.get(url, headers=ADJUSTER)
    assert history.status_code == 200

    screenings = history.json()["screenings"]
    assert len(screenings) == 2
    assert {item["screening_id"] for item in screenings} == {
        first_id,
        second_id,
    }

    latest = client.get(f"{url}/latest", headers=ADJUSTER)
    assert latest.status_code == 200
    assert latest.json()["screening_id"] in {first_id, second_id}

    # Verify persisted metadata, result rows and audit entries.
    with client.app.state.session_factory() as db:
        profile = db.scalar(
            select(ClaimFraudProfile).where(
                ClaimFraudProfile.claim_id == claim_id
            )
        )
        assert profile is not None
        assert profile.raw_metadata == FRAUD_METADATA

        stored = db.scalars(
            select(FraudScreening).where(
                FraudScreening.claim_id == claim_id
            )
        ).all()
        assert len(stored) == 2

        audit_rows = db.scalars(
            select(AuditLog).where(
                AuditLog.entity_id.in_(
                    [profile.profile_id, first_id, second_id]
                )
            )
        ).all()

        assert len(audit_rows) == 4
        assert all(row.actor == USER_IDS["adjuster"] for row in audit_rows)


def test_fraud_screening_rejects_invalid_model_categories(client):
    claim_id = _new_claim(client, "T-FRAUD-002")
    url = f"/api/v1/claims/{claim_id}/fraud-screenings"

    invalid_metadata = {
        **FRAUD_METADATA,
        "Make": "NotARealMake",
    }

    response = client.post(
        url,
        json=invalid_metadata,
        headers=ADJUSTER,
    )

    assert response.status_code == 422

    with client.app.state.session_factory() as db:
        assert db.scalar(
            select(ClaimFraudProfile).where(
                ClaimFraudProfile.claim_id == claim_id
            )
        ) is None

        assert db.scalar(
            select(FraudScreening).where(
                FraudScreening.claim_id == claim_id
            )
        ) is None


def test_fraud_screening_requires_fault(client):
    claim_id = _new_claim(client, "T-FRAUD-003")
    metadata = {
        key: value
        for key, value in FRAUD_METADATA.items()
        if key != "Fault"
    }

    response = client.post(
        f"/api/v1/claims/{claim_id}/fraud-screenings",
        json=metadata,
        headers=ADJUSTER,
    )

    assert response.status_code == 422


def test_fraud_screening_unknown_claim_is_refused(client):
    response = client.post(
        "/api/v1/claims/unknown/fraud-screenings",
        json=FRAUD_METADATA,
        headers=ADJUSTER,
    )

    assert response.status_code == 404


def test_fraud_screening_latest_returns_404_when_none_exists(client):
    claim_id = _new_claim(client, "T-FRAUD-004")

    response = client.get(
        f"/api/v1/claims/{claim_id}/fraud-screenings/latest",
        headers=ADJUSTER,
    )

    assert response.status_code == 404


def _create_claim_with_events(client, number, customer=None, **events):
    response = client.post(
        "/api/v1/claims",
        json={
            "claim_number": number,
            "customer_reference": customer or f"CUST-{number}",
            **events,
        },
        headers=ADJUSTER,
    )
    assert response.status_code == 201, response.text
    return response.json()["claim_id"]


def test_event_fraud_rules_work_without_images(client):
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)

    # A report timestamp before the incident must be flagged.
    claim_id = _create_claim_with_events(
        client,
        "T-EVENT-BEFORE-001",
        incident_at=(now - timedelta(days=1)).isoformat(),
        reported_at=(now - timedelta(days=2)).isoformat(),
    )

    response = client.get(
        f"/api/v1/claims/{claim_id}/fraud-signals",
        headers=ADJUSTER,
    )

    assert response.status_code == 200, response.text
    result = response.json()
    rules = {signal["rule"] for signal in result["signals"]}

    assert result["status"] == "review_required"
    assert "reported_before_incident" in rules


def test_excessive_reporting_delay_is_detected_by_api(client):
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)

    claim_id = _create_claim_with_events(
        client,
        "T-EVENT-DELAY-001",
        incident_at=(now - timedelta(days=5)).isoformat(),
        reported_at=(now - timedelta(days=1)).isoformat(),
    )

    response = client.get(
        f"/api/v1/claims/{claim_id}/fraud-signals",
        headers=ADJUSTER,
    )

    assert response.status_code == 200, response.text
    rules = {signal["rule"] for signal in response.json()["signals"]}

    assert "excessive_reporting_delay" in rules


def test_future_report_timestamp_is_detected_by_api(client):
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)

    claim_id = _create_claim_with_events(
        client,
        "T-EVENT-FUTURE-001",
        reported_at=(now + timedelta(hours=1)).isoformat(),
    )

    response = client.get(
        f"/api/v1/claims/{claim_id}/fraud-signals",
        headers=ADJUSTER,
    )

    assert response.status_code == 200, response.text
    rules = {signal["rule"] for signal in response.json()["signals"]}

    assert "future_report_timestamp" in rules


def test_claim_frequency_threshold_is_detected_by_api(client):
    # Three previous claims for the same customer within 30 days.
    customer = "CUST-FREQUENCY-001"

    for index in range(3):
        _create_claim_with_events(
            client,
            f"T-FREQUENCY-PRIOR-{index}",
            customer=customer,
        )

    current_claim = _create_claim_with_events(
        client,
        "T-FREQUENCY-CURRENT-001",
        customer=customer,
    )

    response = client.get(
        f"/api/v1/claims/{current_claim}/fraud-signals",
        headers=ADJUSTER,
    )

    assert response.status_code == 200, response.text
    result = response.json()
    rules = {signal["rule"] for signal in result["signals"]}

    assert result["status"] == "review_required"
    assert "claim_frequency" in rules

    frequency_signal = next(
        signal for signal in result["signals"]
        if signal["rule"] == "claim_frequency"
    )
    assert frequency_signal["evidence"]["prior_claim_count"] == 3


def test_event_screening_without_metadata_or_images_is_insufficient(client):
    claim_id = _create_claim_with_events(
        client,
        "T-EVENT-EMPTY-001",
    )

    response = client.get(
        f"/api/v1/claims/{claim_id}/fraud-signals",
        headers=ADJUSTER,
    )

    assert response.status_code == 200, response.text
    result = response.json()

    assert result["status"] == "insufficient_information"
    assert result["signals"] == []


def test_event_fields_reject_naive_timestamps(client):
    response = client.post(
        "/api/v1/claims",
        json={
            "claim_number": "T-EVENT-NAIVE-001",
            "customer_reference": "CUST-EVENT",
            "incident_at": "2026-12-10T10:00:00",
        },
        headers=ADJUSTER,
    )

    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Authentication and authorization
# ---------------------------------------------------------------------------

def test_missing_token_is_rejected(client):
    claim_id = _new_claim(client, "T-AUTH-001")
    assert client.post("/api/v1/claims", json={"claim_number": "T-AUTH-002"}).status_code == 401
    assert client.get(f"/api/v1/claims/{claim_id}").status_code == 401
    assert client.post(f"/api/v1/claims/{claim_id}/assess").status_code == 401


def test_invalid_tokens_are_rejected(client, make_token):
    payload = {"claim_number": "T-AUTH-010"}
    garbage = {"Authorization": "Bearer not-a-real-jwt"}
    wrong_secret = {"Authorization": "Bearer " + make_token(
        USER_IDS["adjuster"], "adjuster", secret="a-different-secret-that-is-also-long-enough-123")}
    unknown_user = {"Authorization": "Bearer " + make_token("no-such-user", "admin")}

    for headers in (garbage, wrong_secret, unknown_user):
        assert client.post("/api/v1/claims", json=payload, headers=headers).status_code == 401
    assert client.post("/api/v1/claims", json=payload,
                       headers={"Authorization": "Basic abc123"}).status_code == 401      # not a bearer scheme


def test_expired_token_is_rejected(client, make_token):
    expired = {"Authorization": "Bearer " + make_token(
        USER_IDS["adjuster"], "adjuster", expires_in=timedelta(minutes=-5))}
    assert client.post("/api/v1/claims", json={"claim_number": "T-AUTH-020"}, headers=expired).status_code == 401


def test_inactive_user_cannot_authenticate(client):
    response = client.post("/api/v1/claims", json={"claim_number": "T-AUTH-025"}, headers=INACTIVE_HEADERS)
    assert response.status_code == 401


def test_x_actor_id_is_not_an_identity(client):
    # The header alone authenticates nothing, and next to a valid token it never becomes the audit actor.
    assert client.post("/api/v1/claims", json={"claim_number": "T-AUTH-030"},
                       headers={"X-Actor-ID": "adj-1"}).status_code == 401

    spoofed = client.post("/api/v1/claims", json={"claim_number": "T-AUTH-031"},
                          headers={**ADJUSTER, "X-Actor-ID": "someone-else"})
    assert spoofed.status_code == 201
    with client.app.state.session_factory() as db:
        row = db.scalar(select(AuditLog).where(AuditLog.entity_id == spoofed.json()["claim_id"],
                                               AuditLog.action == "claim_created"))
    assert row.actor == USER_IDS["adjuster"]


def test_viewer_cannot_write(client):
    claim_id = _new_claim(client, "T-AUTH-040")
    name, data = _photo()
    _upload(client, claim_id, name, data)
    assessment_id = client.post(f"/api/v1/claims/{claim_id}/assess", headers=ADJUSTER).json()["assessment_id"]

    assert client.post("/api/v1/claims", json={"claim_number": "T-AUTH-041"}, headers=VIEWER).status_code == 403
    assert client.post(f"/api/v1/claims/{claim_id}/images",
                       files={"file": ("again.jpg", data, "image/jpeg")}, headers=VIEWER).status_code == 403
    assert client.post(f"/api/v1/claims/{claim_id}/assess", headers=VIEWER).status_code == 403
    assert client.post(f"/api/v1/claims/{claim_id}/fraud-screenings", json=FRAUD_METADATA,
                       headers=VIEWER).status_code == 403
    assert client.post(f"/api/v1/assessments/{assessment_id}/review", json={"decision": "approve"},
                       headers=VIEWER).status_code == 403

    # Nothing was written by the viewer.
    assert len(client.get(f"/api/v1/claims/{claim_id}/assessments", headers=ADJUSTER).json()) == 1
    assert client.get(f"/api/v1/assessments/{assessment_id}/reviews", headers=ADJUSTER).json() == []


def test_viewer_can_read(client):
    claim_id = _new_claim(client, "T-AUTH-050")
    assert client.get(f"/api/v1/claims/{claim_id}", headers=VIEWER).status_code == 200
    assert client.get(f"/api/v1/claims/{claim_id}/fraud-signals", headers=VIEWER).status_code == 200


def test_admin_can_write_and_audit_actor_is_the_admin(client):
    response = client.post("/api/v1/claims", json={"claim_number": "T-AUTH-060"}, headers=ADMIN)
    assert response.status_code == 201
    with client.app.state.session_factory() as db:
        row = db.scalar(select(AuditLog).where(AuditLog.entity_id == response.json()["claim_id"],
                                               AuditLog.action == "claim_created"))
    assert row.actor == USER_IDS["admin"]

def test_every_sensitive_read_requires_a_token(client):
    claim_id = _new_claim(client, "T-AUTH-070")
    name, data = _photo()
    image_id = _upload(client, claim_id, name, data).json()["image_id"]
    assessment_id = client.post(f"/api/v1/claims/{claim_id}/assess", headers=ADJUSTER).json()["assessment_id"]

    urls = [
        "/api/v1/claims",
        f"/api/v1/claims/{claim_id}",
        f"/api/v1/claims/{claim_id}/images/{image_id}/file",
        f"/api/v1/claims/{claim_id}/fraud-signals",
        f"/api/v1/claims/{claim_id}/fraud-screenings",
        f"/api/v1/claims/{claim_id}/fraud-screenings/latest",
        f"/api/v1/claims/{claim_id}/assessment",
        f"/api/v1/claims/{claim_id}/assessments",
        f"/api/v1/assessments/{assessment_id}",
        f"/api/v1/assessments/{assessment_id}/reviews",
    ]
    bad_token = {"Authorization": "Bearer not-a-real-jwt"}

    for url in urls:
        assert client.get(url).status_code == 401, f"no token: {url}"
        assert client.get(url, headers=bad_token).status_code == 401, f"bad token: {url}"
        # every authenticated role may read (404 is fine for "latest screening" when none exists yet)
        for role_headers in (VIEWER, ADJUSTER, ADMIN):
            assert client.get(url, headers=role_headers).status_code in (200, 404), f"authenticated read: {url}"


def test_health_is_public_but_models_and_stateless_assess_are_protected(client):
    assert client.get("/api/v1/health").status_code == 200                      # stays public

    assert client.get("/api/v1/models").status_code == 401
    assert client.get("/api/v1/models", headers=VIEWER).status_code == 200      # any active role may read

    name, data = _photo()
    files = lambda: {"file": (name, data, "image/jpeg")}
    assert client.post("/api/v1/assess", files=files()).status_code == 401
    assert client.post("/api/v1/assess", files=files(), headers=VIEWER).status_code == 403
    assert client.post("/api/v1/assess", files=files(), headers=ADJUSTER).status_code == 200


def test_startup_refuses_a_missing_or_weak_jwt_secret(monkeypatch):
    from api.main import _validate_auth_config

    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError):
        _validate_auth_config()

    monkeypatch.setenv("JWT_SECRET_KEY", "too-short")
    with pytest.raises(RuntimeError):
        _validate_auth_config()

    monkeypatch.setenv("JWT_SECRET_KEY", "x" * 32)
    _validate_auth_config()                                                       # strong enough: no error

# ---------------------------------------------------------------------------
# User management
# ---------------------------------------------------------------------------

def _login(client, username, password):
    return client.post("/api/v1/auth/login", json={"username": username, "password": password})


def test_user_management_is_admin_only(client, make_token):
    new_user = {"username": "denied-user", "password": "A-long-enough-pass-1", "role": "viewer"}
    assert client.post("/api/v1/users", json=new_user).status_code == 401
    assert client.get("/api/v1/users").status_code == 401

    for headers in (ADJUSTER, VIEWER):
        assert client.post("/api/v1/users", json=new_user, headers=headers).status_code == 403
        assert client.get("/api/v1/users", headers=headers).status_code == 403
        assert client.post("/api/v1/users/unknown-user/deactivate", headers=headers).status_code == 403
        assert client.post("/api/v1/users/unknown-user/activate", headers=headers).status_code == 403

    # The database role is authoritative: a token that merely claims "admin" for a viewer is still a viewer.
    forged = {"Authorization": "Bearer " + make_token(USER_IDS["viewer"], role="admin")}
    assert client.post("/api/v1/users", json=new_user, headers=forged).status_code == 403


def test_admin_creates_a_user_who_can_log_in(client):
    password = "Another-Long-Pass-42"
    response = client.post("/api/v1/users", json={"username": "New.Adjuster", "password": password,
                                                  "role": "adjuster"}, headers=ADMIN)
    assert response.status_code == 201
    body = response.json()
    assert body["username"] == "new.adjuster" and body["role"] == "adjuster" and body["is_active"] is True
    assert "password" not in body and "password_hash" not in body

    login = _login(client, "new.adjuster", password)
    assert login.status_code == 200 and login.json()["token_type"] == "bearer"
    token = {"Authorization": f"Bearer {login.json()['access_token']}"}
    assert client.post("/api/v1/claims", json={"claim_number": "T-USER-001"}, headers=token).status_code == 201

    with client.app.state.session_factory() as db:
        row = db.scalar(select(AuditLog).where(AuditLog.entity_id == body["user_id"],
                                               AuditLog.action == "user_created"))
    assert row.actor == USER_IDS["admin"] and password not in str(row.details)

    listing = client.get("/api/v1/users", headers=ADMIN)
    assert listing.status_code == 200
    assert body["user_id"] in {u["user_id"] for u in listing.json()}
    assert all("password_hash" not in u and "password" not in u for u in listing.json())


def test_user_creation_validation(client):
    ok = {"username": "valid-user", "password": "A-long-enough-pass-1", "role": "viewer"}
    post = lambda **changes: client.post("/api/v1/users", json={**ok, **changes}, headers=ADMIN)

    short = post(password="short-pw")
    assert short.status_code == 422 and "short-pw" not in short.text           # a rejected password is never echoed
    assert post(password="x" * 73).status_code == 422                           # beyond bcrypt's 72 bytes
    assert post(role="admin").status_code == 422                                # admins are not created here
    assert post(role="superuser").status_code == 422
    assert post(username="ab").status_code == 422
    assert post(username="bad name!").status_code == 422

    assert post().status_code == 201
    assert post(username="VALID-USER").status_code == 409                       # duplicate, case-insensitive


def test_admin_can_deactivate_and_reactivate_a_user(client):
    password = "Deactivate-Test-Pass-7"
    created = client.post("/api/v1/users", json={"username": "temp-user", "password": password,
                                                 "role": "adjuster"}, headers=ADMIN).json()
    user_id = created["user_id"]
    token = {"Authorization": f"Bearer {_login(client, 'temp-user', password).json()['access_token']}"}
    assert client.get("/api/v1/claims", headers=token).status_code == 200

    off = client.post(f"/api/v1/users/{user_id}/deactivate", headers=ADMIN)
    assert off.status_code == 200 and off.json()["is_active"] is False
    assert client.get("/api/v1/claims", headers=token).status_code == 401       # the existing token stops working at once
    refused = _login(client, "temp-user", password)
    assert refused.status_code == 401 and refused.json()["detail"] == "Invalid username or password"

    on = client.post(f"/api/v1/users/{user_id}/activate", headers=ADMIN)
    assert on.status_code == 200 and on.json()["is_active"] is True
    assert _login(client, "temp-user", password).status_code == 200

    with client.app.state.session_factory() as db:
        rows = db.scalars(select(AuditLog).where(AuditLog.entity_id == user_id).order_by(AuditLog.audit_id)).all()
    assert [(r.actor, r.action) for r in rows] == [(USER_IDS["admin"], "user_created"),
                                                   (USER_IDS["admin"], "user_deactivated"),
                                                   (USER_IDS["admin"], "user_activated")]

    assert client.post(f"/api/v1/users/{USER_IDS['admin']}/deactivate", headers=ADMIN).status_code == 400   # no self-lockout
    assert client.post("/api/v1/users/unknown/deactivate", headers=ADMIN).status_code == 404
    assert client.post("/api/v1/users/unknown/activate", headers=ADMIN).status_code == 404