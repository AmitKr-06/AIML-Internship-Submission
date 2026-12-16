"""
The basic database operations. Every operation that changes data also writes its audit entry in the same
commit, so the audit log cannot miss an action.

  create_claim, add_image      who opened the claim and who uploaded the photo
  save_assessment              stores one model run (always a NEW row) with its boxes
  add_review                   stores the adjuster's decision; the assessment row is never touched
  list_assessments             the history of a claim, newest first
  list_claims                  all claims, newest first (dashboard)
  list_other_images            every image of other claims (near-duplicate comparison)
"""
from typing import Dict, List, Optional, Tuple

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from api.db.models import (REVIEW_DECISIONS, AdjusterReview, Assessment, AuditLog, 
                           Claim, ClaimFraudProfile, ClaimImage, DamageDetection, FraudScreening)


# Adds one audit entry to the current transaction (the caller commits).
def _audit(db: Session, actor: str, action: str, entity_type: str, entity_id: str, details: Optional[Dict] = None) -> None:
    db.add(AuditLog(actor=actor, action=action, entity_type=entity_type, entity_id=entity_id, details=details))


def create_claim(
    db: Session,
    actor: str,
    claim_number: str,
    customer_reference: Optional[str] = None,
    vehicle_details: Optional[Dict] = None,
    *,
    incident_at=None,
    reported_at=None,
    incident_latitude: Optional[float] = None,
    incident_longitude: Optional[float] = None,
) -> Claim:
    claim = Claim(
        claim_number=claim_number,
        customer_reference=customer_reference,
        vehicle_details=vehicle_details,
        incident_at=incident_at,
        reported_at=reported_at,
        incident_latitude=incident_latitude,
        incident_longitude=incident_longitude,
    )

    db.add(claim)
    db.flush()

    # Do not put precise coordinates or event timestamps in the audit log.
    _audit(
        db,
        actor,
        "claim_created",
        "claim",
        claim.claim_id,
        {"claim_number": claim_number},
    )

    db.commit()
    return claim


def save_fraud_profile(db: Session, actor: str, claim_id: str, raw_metadata: Dict) -> ClaimFraudProfile:
    """Create or update the fraud metadata profile for one claim."""
    if db.get(Claim, claim_id) is None:
        raise ValueError(f"Claim not found: {claim_id}")

    profile = db.scalars(select(ClaimFraudProfile).where(ClaimFraudProfile.claim_id == claim_id)).first()

    if profile is None:
        profile = ClaimFraudProfile(claim_id=claim_id, raw_metadata=dict(raw_metadata))
        db.add(profile)
        action = "fraud_profile_created"
    else:
        profile.raw_metadata = dict(raw_metadata)
        action = "fraud_profile_updated"
    db.flush()

    # Record field names, not submitted metadata values.
    _audit(db, actor, action, "fraud_profile", profile.profile_id,
        {"claim_id": claim_id, "fields": sorted(raw_metadata.keys())})
    db.commit()
    return profile


def get_fraud_profile(db: Session, claim_id: str) -> Optional[ClaimFraudProfile]:
    """Retrieve the fraud metadata profile for one claim."""
    query = select(ClaimFraudProfile).where(ClaimFraudProfile.claim_id == claim_id)
    return db.scalars(query).first()


def save_fraud_screening(db: Session, actor: str, claim_id: str, screening_result: Dict) -> FraudScreening:
    """Persist one fraud inference result and its audit entry."""
    if db.get(Claim, claim_id) is None:
        raise ValueError(f"Claim not found: {claim_id}")

    screening = FraudScreening(
        claim_id=claim_id,
        fraud_probability=screening_result["fraud_probability"],
        priority_band=screening_result["priority_band"],
        investigation_required=screening_result["investigation_required"],
        decision_threshold=screening_result["decision_threshold"],
        threshold_status=screening_result["threshold_status"],
        automatic_rejection=screening_result["automatic_rejection"],
        human_review_required=screening_result["human_review_required"],
        dataset_period=screening_result["dataset_period"],
        note=screening_result["note"],
        result=dict(screening_result),
    )

    db.add(screening)
    db.flush()

    _audit(db, actor, "fraud_screening_created", "fraud_screening", screening.screening_id,
        {
            "claim_id": claim_id,
            "priority_band": screening.priority_band,
            "investigation_required": screening.investigation_required,
            "automatic_rejection": screening.automatic_rejection,
        })

    db.commit()
    db.refresh(screening)
    return screening


def save_fraud_submission(db: Session, actor: str, claim_id: str, raw_metadata: Dict, screening_result: Dict) -> Tuple[ClaimFraudProfile, FraudScreening]:
    """
    Save the fraud metadata profile, screening result, and both audit
    entries in one transaction.
    """
    if db.get(Claim, claim_id) is None:
        raise ValueError(f"Claim not found: {claim_id}")

    # Enforce the project's human-review safety contract.
    if screening_result.get("automatic_rejection") is not False:
        raise ValueError("Automatic fraud rejection is prohibited.")

    if screening_result.get("human_review_required") is not True:
        raise ValueError("Fraud screening must require human review.")

    try:
        profile = db.scalars(
            select(ClaimFraudProfile).where(ClaimFraudProfile.claim_id == claim_id)).first()

        if profile is None:
            profile = ClaimFraudProfile(claim_id=claim_id, raw_metadata=dict(raw_metadata))
            db.add(profile)
            profile_action = "fraud_profile_created"
        else:
            profile.raw_metadata = dict(raw_metadata)
            profile_action = "fraud_profile_updated"

        db.flush()

        _audit(db, actor, profile_action, "fraud_profile",
            profile.profile_id,
            {
                "claim_id": claim_id,
                "fields": sorted(raw_metadata.keys()),
            },
        )

        screening = FraudScreening(
            claim_id=claim_id,
            fraud_probability=screening_result["fraud_probability"],
            priority_band=screening_result["priority_band"],
            investigation_required=screening_result["investigation_required"],
            decision_threshold=screening_result["decision_threshold"],
            threshold_status=screening_result["threshold_status"],
            automatic_rejection=False,
            human_review_required=True,
            dataset_period=screening_result["dataset_period"],
            note=screening_result["note"],
            result=dict(screening_result),
        )

        db.add(screening)
        db.flush()

        _audit(db, actor, "fraud_screening_created", "fraud_screening", screening.screening_id,
            {
                "claim_id": claim_id,
                "priority_band": screening.priority_band,
                "investigation_required": screening.investigation_required,
                "automatic_rejection": False,
            },
        )

        # Both records and both audit entries commit together.
        db.commit()

        db.refresh(profile)
        db.refresh(screening)

        return profile, screening

    except Exception:
        db.rollback()
        raise


def get_fraud_screening(db: Session, claim_id: str) -> Optional[FraudScreening]:
    """Return the latest fraud screening for a claim."""
    query = (select(FraudScreening).where(FraudScreening.claim_id == claim_id)
        .order_by(FraudScreening.created_at.desc(),FraudScreening.screening_id.desc()))
    return db.scalars(query).first()

def list_fraud_screenings(db: Session, claim_id: str) -> List[FraudScreening]:
    """Return all fraud screening runs, newest first."""
    query = (select(FraudScreening).where(FraudScreening.claim_id == claim_id)
        .order_by(FraudScreening.created_at.desc(), FraudScreening.screening_id.desc()))
    return list(db.scalars(query).all())


def add_image(db: Session, actor: str, claim_id: str, storage_path: str, original_filename: str, sha256: str,
              file_bytes: int, width: Optional[int] = None, height: Optional[int] = None,
              phash: Optional[str] = None) -> ClaimImage:
    image = ClaimImage(claim_id=claim_id, storage_path=storage_path, original_filename=original_filename,
                       sha256=sha256, phash=phash, file_bytes=file_bytes, width=width, height=height)
    db.add(image)
    db.flush()
    _audit(db, actor, "image_uploaded", "image", image.image_id, {"claim_id": claim_id, "sha256": sha256})
    db.commit()
    return image


# Stores one pipeline result (the dict from ClaimPipeline.assess) as a new assessment with its boxes.
def save_assessment(db: Session, image: ClaimImage, result: Dict, actor: str = "system") -> Assessment:
    severity = result.get("severity_assessment") or {}
    cost = (severity.get("cost_estimate") or {}).get("plain")
    gate = result.get("gate") or {}

    assessment = Assessment(
        claim_id=image.claim_id, image_id=image.image_id, status=result["status"],
        outcome=gate.get("outcome"), manual_review=gate.get("manual_review"),
        triage_tier=severity.get("triage_tier"), risk_score=severity.get("risk_score"),
        severity_class=severity.get("severity_class"), expected_multiplier=severity.get("expected_multiplier"),
        cost_low_inr=cost["low"] if cost else None, cost_high_inr=cost["high"] if cost else None,
        detection_count=len(severity.get("detections", [])), result=result, model_versions=result["model_versions"],
    )
    db.add(assessment)
    db.flush()
    for d in severity.get("detections", []):
        x, y, w, h = d["bbox"]
        db.add(DamageDetection(assessment_id=assessment.assessment_id, damage_class=d["class"],
                               confidence=d["confidence"], bbox_x=x, bbox_y=y, bbox_w=w, bbox_h=h))
    _audit(db, actor, "assessment_created", "assessment", assessment.assessment_id,
           {"image_id": image.image_id, "outcome": assessment.outcome, "status": assessment.status})
    db.commit()
    return assessment


# Stores an adjuster's decision. Overrides are separate columns: the model output stays as it was.

def add_review(
    db: Session,
    actor: str,
    assessment_id: str,
    decision: str,
    comments: Optional[str] = None,
    override_severity: Optional[str] = None,
    override_cost_low_inr: Optional[int] = None,
    override_cost_high_inr: Optional[int] = None,
    override_reason: Optional[str] = None,
) -> AdjusterReview:
    if decision not in REVIEW_DECISIONS:
        raise ValueError(
            f"decision must be one of {REVIEW_DECISIONS}, got {decision!r}"
        )

    override_present = any(
        value is not None
        for value in (
            override_severity,
            override_cost_low_inr,
            override_cost_high_inr,
        )
    )

    if override_present:
        if not isinstance(override_reason, str) or not override_reason.strip():
            raise ValueError("an override needs a non-empty reason")

    elif override_reason is not None:
        raise ValueError("override_reason cannot be supplied without an override")

    if override_severity is not None and override_severity not in {
        "minor", "moderate", "severe"
    }:
        raise ValueError("override_severity must be minor, moderate, or severe")

    if override_cost_low_inr is not None and override_cost_low_inr < 0:
        raise ValueError("override_cost_low_inr cannot be negative")

    if override_cost_high_inr is not None and override_cost_high_inr < 0:
        raise ValueError("override_cost_high_inr cannot be negative")

    if (
        override_cost_low_inr is not None
        and override_cost_high_inr is not None
        and override_cost_low_inr > override_cost_high_inr
    ):
        raise ValueError("override_cost_low_inr must not be above override_cost_high_inr")

    if override_reason is not None:
        override_reason = override_reason.strip()

    review = AdjusterReview(
        assessment_id=assessment_id,
        reviewer_id=actor,
        decision=decision,
        comments=comments,
        override_severity=override_severity,
        override_cost_low_inr=override_cost_low_inr,
        override_cost_high_inr=override_cost_high_inr,
        override_reason=override_reason,
    )

    db.add(review)
    db.flush()

    _audit(
        db,
        actor,
        "review_added",
        "assessment",
        assessment_id,
        {
            "review_id": review.review_id,
            "decision": decision,
            "override": override_present,
        },
    )

    db.commit()
    return review



# All assessments of a claim, newest first.
def list_assessments(db: Session, claim_id: str) -> List[Assessment]:
    query = select(Assessment).where(Assessment.claim_id == claim_id).order_by(Assessment.created_at.desc())
    return list(db.scalars(query))


# List claims, newest first (used by the dashboard). Images are loaded in one extra query, not one per claim.
def list_claims(db: Session, limit: int = 100, offset: int = 0) -> List[Claim]:
    query = (select(Claim).options(selectinload(Claim.images))
             .order_by(Claim.created_at.desc()).limit(limit).offset(offset))
    return list(db.scalars(query))


# Getters used by the routes.
def get_claim(db: Session, claim_id: str) -> Optional[Claim]:
    return db.get(Claim, claim_id)


def get_image(db: Session, image_id: str) -> Optional[ClaimImage]:
    return db.get(ClaimImage, image_id)


def get_assessment(db: Session, assessment_id: str) -> Optional[Assessment]:
    return db.get(Assessment, assessment_id)


# The copy of this exact file (same hash) already stored for this claim, if any.
def find_image(db: Session, claim_id: str, sha256: str) -> Optional[ClaimImage]:
    query = select(ClaimImage).where(ClaimImage.claim_id == claim_id, ClaimImage.sha256 == sha256)
    return db.scalars(query).first()


# The most recently uploaded image of a claim.
def latest_image(db: Session, claim_id: str) -> Optional[ClaimImage]:
    query = select(ClaimImage).where(ClaimImage.claim_id == claim_id).order_by(ClaimImage.uploaded_at.desc())
    return db.scalars(query).first()


def count_prior_customer_claims(
    db: Session,
    customer_reference: Optional[str],
    current_claim_id: str,
    window_start,
    current_created_at,
) -> int:
    """
    Count earlier claims for the same customer within a rolling window.

    The current claim is excluded. Claims created after the current
    claim are also excluded.
    """
    if (
        not customer_reference
        or not customer_reference.strip()
        or current_created_at is None
        or window_start is None
    ):
        return 0

    query = (
        select(func.count(Claim.claim_id))
        .where(
            Claim.customer_reference == customer_reference,
            Claim.claim_id != current_claim_id,
            Claim.created_at >= window_start,
            Claim.created_at <= current_created_at,
        )
    )

    return int(db.scalar(query) or 0)


# Every image stored under a different claim (what a claim's photos are compared against).
def list_other_images(db: Session, claim_id: str) -> List[ClaimImage]:
    return list(db.scalars(select(ClaimImage).where(ClaimImage.claim_id != claim_id)))


def list_reviews(db: Session, assessment_id: str) -> List[AdjusterReview]:
    query = select(AdjusterReview).where(AdjusterReview.assessment_id == assessment_id).order_by(AdjusterReview.reviewed_at)
    return list(db.scalars(query))