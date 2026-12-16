"""
Database tests on an in-memory SQLite database (no server needed).
They check the rules that matter: assessments are never overwritten, reviews do not change the model output,
every action leaves an audit entry, and duplicates and bad decisions are refused.
"""
import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from datetime import datetime, timedelta, timezone
from api.db.crud import (add_image, add_review, create_claim, count_prior_customer_claims, list_assessments, 
                         save_assessment,save_fraud_submission, get_fraud_profile, get_fraud_screening, list_fraud_screenings)
from api.db.models import AdjusterReview, AuditLog, DamageDetection, ClaimFraudProfile, FraudScreening
from api.db.session import init_db, make_engine, make_session_factory

# A result shaped like ClaimPipeline.assess() output.
RESULT = {
    "status": "ok", "decision": "advisory_only", "adjuster_review_required": True, "image": "a.jpg",
    "gate": {"outcome": "continue_to_severity", "reason": "x", "manual_review": False},
    "severity_assessment": {
        "triage_tier": "human_review", "risk_score": 0.22, "severity_class": "minor", "expected_multiplier": 1.28,
        "cost_estimate": {"plain": {"low": 7150, "high": 10725}, "merged": {"low": 7150, "high": 10725},
                          "primary": "plain", "currency": "INR"},
        "detections": [{"class": "dent", "confidence": 0.62, "bbox": [0.27, 0.25, 0.23, 0.17]},
                       {"class": "scratch", "confidence": 0.31, "bbox": [0.54, 0.48, 0.08, 0.13]}],
    },
    "model_versions": {"damage_yolo_sha256": "22c87876dcf7"}, "disclaimer": "Advisory only",
}


@pytest.fixture
def db():
    engine = make_engine("sqlite://")
    init_db(engine)
    with make_session_factory(engine)() as session:
        yield session


@pytest.fixture
def image(db):
    claim = create_claim(db, "adj-1", "CLM-001", "CUST-9", {"make": "Maruti"})
    return add_image(db, "adj-1", claim.claim_id, "uploads/a.jpg", "a.jpg", "ab" * 32, 1234, 1000, 667)


def test_assessment_stores_summary_boxes_and_full_result(db, image):
    a = save_assessment(db, image, RESULT)
    assert (a.outcome, a.triage_tier, a.cost_low_inr, a.cost_high_inr, a.detection_count) == \
           ("continue_to_severity", "human_review", 7150, 10725, 2)
    assert a.result == RESULT
    boxes = db.scalars(select(DamageDetection).where(DamageDetection.assessment_id == a.assessment_id)).all()
    assert sorted(b.damage_class for b in boxes) == ["dent", "scratch"]


def test_a_new_run_adds_a_row_and_keeps_the_old_one(db, image):
    first = save_assessment(db, image, RESULT)
    second = save_assessment(db, image, {**RESULT, "gate": {**RESULT["gate"], "outcome": "manual_review"}})
    history = list_assessments(db, image.claim_id)
    assert len(history) == 2 and first.assessment_id != second.assessment_id
    assert {a.outcome for a in history} == {"continue_to_severity", "manual_review"}


def test_review_leaves_the_model_output_unchanged(db, image):
    a = save_assessment(db, image, RESULT)
    add_review(db, "adj-7", a.assessment_id, "approve", comments="looks right",
               override_cost_low_inr=9000, override_cost_high_inr=12000, override_reason="garage quote")
    db.refresh(a)
    assert (a.cost_low_inr, a.cost_high_inr) == (7150, 10725) and a.result == RESULT
    review = db.scalars(select(AdjusterReview)).one()
    assert (review.reviewer_id, review.override_cost_low_inr) == ("adj-7", 9000)


def test_override_without_a_reason_is_refused(db, image):
    a = save_assessment(db, image, RESULT)
    with pytest.raises(ValueError):
        add_review(db, "adj-7", a.assessment_id, "approve", override_severity="severe")


def test_zero_cost_override_without_reason_is_refused(db, image):
    assessment = save_assessment(db, image, RESULT)

    with pytest.raises(ValueError, match="override needs a non-empty reason"):
        add_review(
            db,
            "adj-7",
            assessment.assessment_id,
            "approve",
            override_cost_low_inr=0,
        )


def test_whitespace_only_override_reason_is_refused(db, image):
    assessment = save_assessment(db, image, RESULT)

    with pytest.raises(ValueError, match="override needs a non-empty reason"):
        add_review(
            db,
            "adj-7",
            assessment.assessment_id,
            "approve",
            override_severity="severe",
            override_reason="   ",
        )


def test_override_reason_without_override_is_refused(db, image):
    assessment = save_assessment(db, image, RESULT)

    with pytest.raises(ValueError, match="cannot be supplied without an override"):
        add_review(
            db,
            "adj-7",
            assessment.assessment_id,
            "approve",
            override_reason="No actual override",
        )


def test_zero_cost_override_with_reason_is_accepted(db, image):
    assessment = save_assessment(db, image, RESULT)

    review = add_review(
        db,
        "adj-7",
        assessment.assessment_id,
        "approve",
        override_cost_low_inr=0,
        override_cost_high_inr=0,
        override_reason="Verified zero repair cost",
    )

    assert review.override_cost_low_inr == 0
    assert review.override_cost_high_inr == 0
    assert review.override_reason == "Verified zero repair cost"

def test_unknown_decision_is_refused(db, image):
    a = save_assessment(db, image, RESULT)
    with pytest.raises(ValueError):
        add_review(db, "adj-7", a.assessment_id, "auto_approved")


def test_every_action_leaves_an_audit_entry(db, image):
    a = save_assessment(db, image, RESULT)
    add_review(db, "adj-7", a.assessment_id, "escalate")
    actions = [(row.actor, row.action) for row in db.scalars(select(AuditLog).order_by(AuditLog.audit_id))]
    assert actions == [("adj-1", "claim_created"), ("adj-1", "image_uploaded"),
                       ("system", "assessment_created"), ("adj-7", "review_added")]


def test_duplicate_claim_number_and_duplicate_image_are_refused(db, image):
    with pytest.raises(IntegrityError):
        create_claim(db, "adj-1", "CLM-001")
    db.rollback()
    with pytest.raises(IntegrityError):
        add_image(db, "adj-1", image.claim_id, "uploads/b.jpg", "b.jpg", "ab" * 32, 99)


def test_error_result_is_stored_without_gate_or_boxes(db, image):
    error = {"status": "error", "decision": "advisory_only", "error": "processing_failed", "message": "boom",
             "model_versions": {"damage_yolo_sha256": "22c87876dcf7"}}
    a = save_assessment(db, image, error)
    assert a.status == "error" and a.outcome is None and a.detection_count == 0


FRAUD_METADATA = {
    "Month": "Dec",
    "WeekOfMonth": 2,
    "Make": "Honda",
    "Fault": "Policy Holder",
    "PolicyType": "Sedan - Collision",
    "Deductible": "300",
    "AgeOfPolicyHolder": "31 to 35",
    "AddressChange_Claim": "No",
    "AgeOfVehicle": "3 years",
}

FRAUD_RESULT = {
    "fraud_probability": 0.15,
    "priority_band": "HIGH",
    "investigation_required": True,
    "decision_threshold": 0.10,
    "threshold_status": "provisional",
    "automatic_rejection": False,
    "human_review_required": True,
    "dataset_period": "1994-1996",
    "note": "Investigation prioritisation only.",
}


def test_fraud_submission_saves_profile_screening_and_audit_atomically(db):
    claim = create_claim(db, "adj-1", "FRAUD-001")

    profile, screening = save_fraud_submission(db, "adj-1", claim.claim_id, FRAUD_METADATA, FRAUD_RESULT)

    assert profile.claim_id == claim.claim_id
    assert profile.raw_metadata == FRAUD_METADATA

    assert screening.claim_id == claim.claim_id
    assert screening.fraud_probability == 0.15
    assert screening.priority_band == "HIGH"
    assert screening.investigation_required is True
    assert screening.automatic_rejection is False
    assert screening.human_review_required is True
    assert screening.result == FRAUD_RESULT

    assert get_fraud_profile(db, claim.claim_id).profile_id == profile.profile_id
    assert get_fraud_screening(db, claim.claim_id).screening_id == screening.screening_id
    assert len(list_fraud_screenings(db, claim.claim_id)) == 1

    actions = db.scalars(
        select(AuditLog).where(
            AuditLog.action.in_(["fraud_profile_created", "fraud_screening_created"])
        )).all()

    assert {entry.action for entry in actions} == {"fraud_profile_created", "fraud_screening_created"}
    assert all(entry.actor == "adj-1" for entry in actions)


def test_failed_fraud_submission_rolls_back_profile_screening_and_audit(db):
    claim = create_claim(db, "adj-1", "FRAUD-002")

    invalid_result = {
        key: value
        for key, value in FRAUD_RESULT.items()
        if key != "note"
    }

    with pytest.raises(KeyError):
        save_fraud_submission(
            db,
            "adj-1",
            claim.claim_id,
            FRAUD_METADATA,
            invalid_result,
        )

    assert get_fraud_profile(db, claim.claim_id) is None
    assert get_fraud_screening(db, claim.claim_id) is None

    fraud_audits = db.scalars(
        select(AuditLog).where(
            AuditLog.entity_type.in_([
                "fraud_profile",
                "fraud_screening",
            ])
        )
    ).all()

    assert fraud_audits == []


def test_fraud_submission_rejects_automatic_rejection(db):
    claim = create_claim(db, "adj-1", "FRAUD-003")

    unsafe_result = {
        **FRAUD_RESULT,
        "automatic_rejection": True,
    }

    with pytest.raises(ValueError, match="Automatic fraud rejection"):
        save_fraud_submission(
            db,
            "adj-1",
            claim.claim_id,
            FRAUD_METADATA,
            unsafe_result,
        )

    assert get_fraud_profile(db, claim.claim_id) is None
    assert get_fraud_screening(db, claim.claim_id) is None


def test_repeated_fraud_submissions_preserve_screening_history(db):
    claim = create_claim(db, "adj-1", "FRAUD-004")

    _, first = save_fraud_submission(
        db, "adj-1", claim.claim_id, FRAUD_METADATA, FRAUD_RESULT
    )

    updated_result = {
        **FRAUD_RESULT,
        "fraud_probability": 0.25,
        "priority_band": "HIGH",
    }

    _, second = save_fraud_submission(
        db, "adj-1", claim.claim_id, FRAUD_METADATA, updated_result
    )

    history = list_fraud_screenings(db, claim.claim_id)

    assert len(history) == 2
    assert first.screening_id != second.screening_id
    assert {item.fraud_probability for item in history} == {0.15, 0.25}

    latest = get_fraud_screening(db, claim.claim_id)
    assert latest.screening_id in {first.screening_id, second.screening_id}


def test_count_prior_customer_claims_respects_window_and_excludes_current(db):
    now = datetime(2026, 12, 15, 12, tzinfo=timezone.utc)

    old = create_claim(
        db, "adj-1", "FREQ-OLD", "CUST-FREQ",
    )
    old.created_at = now - timedelta(days=40)

    first = create_claim(
        db, "adj-1", "FREQ-001", "CUST-FREQ",
    )
    first.created_at = now - timedelta(days=10)

    second = create_claim(
        db, "adj-1", "FREQ-002", "CUST-FREQ",
    )
    second.created_at = now - timedelta(days=2)

    current = create_claim(
        db, "adj-1", "FREQ-CURRENT", "CUST-FREQ",
    )
    current.created_at = now

    future = create_claim(
        db, "adj-1", "FREQ-FUTURE", "CUST-FREQ",
    )
    future.created_at = now + timedelta(days=1)

    db.commit()

    count = count_prior_customer_claims(
        db,
        customer_reference="CUST-FREQ",
        current_claim_id=current.claim_id,
        window_start=now - timedelta(days=30),
        current_created_at=current.created_at,
    )

    assert count == 2


def test_count_prior_customer_claims_does_not_mix_customers(db):
    now = datetime(2026, 12, 15, 12, tzinfo=timezone.utc)

    create_claim(db, "adj-1", "OTHER-001", "CUST-A")
    current = create_claim(db, "adj-1", "OTHER-002", "CUST-B")
    current.created_at = now
    db.commit()

    count = count_prior_customer_claims(
        db,
        customer_reference="CUST-B",
        current_claim_id=current.claim_id,
        window_start=now - timedelta(days=30),
        current_created_at=current.created_at,
    )

    assert count == 0


def test_count_prior_customer_claims_missing_reference_returns_zero(db):
    current = create_claim(db, "adj-1", "FREQ-MISSING", None)

    count = count_prior_customer_claims(
        db,
        customer_reference=None,
        current_claim_id=current.claim_id,
        window_start=datetime(2026, 12, 1, tzinfo=timezone.utc),
        current_created_at=current.created_at,
    )

    assert count == 0
