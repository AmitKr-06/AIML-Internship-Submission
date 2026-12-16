"""
Database tables (SQLAlchemy 2.0), stage 6 of the plan.

  claims             one row per claim
  claim_images       uploaded photos: file path and hash only (the image bytes stay in file storage)
  assessments        one row per model run. Never updated: a new run adds a new row, so history is kept
  damage_detections  the boxes of one assessment
  adjuster_reviews   the human decision on an assessment. The model output is never changed by a review
  audit_logs         append-only record of who did what and when

Customer data is kept to a reference (no names or contact details). Passwords and the database address
never appear here: the address comes from the DATABASE_URL environment variable (see session.py).
"""
import uuid
from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint, CheckConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# What an adjuster can decide. The model never makes these decisions.
REVIEW_DECISIONS = ("approve", "reject", "escalate", "request_more_info")


def _new_id() -> str:
    return uuid.uuid4().hex


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Claim(Base):
    __tablename__ = "claims"

    claim_id: Mapped[str] = mapped_column(
        String(32), primary_key=True, default=_new_id
    )
    claim_number: Mapped[str] = mapped_column(
        String(64), unique=True, index=True
    )
    customer_reference: Mapped[Optional[str]] = mapped_column(String(64))
    vehicle_details: Mapped[Optional[dict]] = mapped_column(JSON)

    # Claim lifecycle timestamps. created_at remains the submission timestamp.
    incident_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    reported_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # Coordinates of the reported incident, not a trusted policy location.
    incident_latitude: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True
    )
    incident_longitude: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True
    )

    status: Mapped[str] = mapped_column(String(32), default="open")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now
    )

    images: Mapped[List["ClaimImage"]] = relationship(
        back_populates="claim"
    )


class ClaimFraudProfile(Base):
    """Validated-source metadata supplied for fraud screening; one profile per claim."""
    __tablename__ = "claim_fraud_profiles"

    profile_id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    claim_id: Mapped[str] = mapped_column(ForeignKey("claims.claim_id"), unique=True, index=True)
    raw_metadata: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)


class FraudScreening(Base):
    """Immutable result of one fraud-risk screening run."""
    __tablename__ = "fraud_screenings"

    screening_id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    claim_id: Mapped[str] = mapped_column(ForeignKey("claims.claim_id"), index=True)
    fraud_probability: Mapped[float] = mapped_column(Float)
    priority_band: Mapped[str] = mapped_column(String(16))
    investigation_required: Mapped[bool] = mapped_column(Boolean)
    decision_threshold: Mapped[float] = mapped_column(Float)
    threshold_status: Mapped[str] = mapped_column(String(32))
    automatic_rejection: Mapped[bool] = mapped_column(Boolean, default=False)
    human_review_required: Mapped[bool] = mapped_column(Boolean, default=True)
    dataset_period: Mapped[str] = mapped_column(String(32))
    note: Mapped[str] = mapped_column(Text)
    result: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class ClaimImage(Base):
    __tablename__ = "claim_images"
    __table_args__ = (UniqueConstraint("claim_id", "sha256", name="one_copy_of_an_image_per_claim"),)
    image_id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    claim_id: Mapped[str] = mapped_column(ForeignKey("claims.claim_id"), index=True)
    storage_path: Mapped[str] = mapped_column(String(500))
    original_filename: Mapped[str] = mapped_column(String(200))
    sha256: Mapped[str] = mapped_column(String(64), index=True)       # same hash in another claim = duplicate signal (later)
    phash: Mapped[Optional[str]] = mapped_column(String(32), index=True)          # 64-bit perceptual hash (hex), for near-duplicate checks
    file_bytes: Mapped[int] = mapped_column(Integer)
    width: Mapped[Optional[int]] = mapped_column(Integer)
    height: Mapped[Optional[int]] = mapped_column(Integer)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    claim: Mapped[Claim] = relationship(back_populates="images")


class Assessment(Base):
    __tablename__ = "assessments"
    assessment_id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    claim_id: Mapped[str] = mapped_column(ForeignKey("claims.claim_id"), index=True)
    image_id: Mapped[str] = mapped_column(ForeignKey("claim_images.image_id"), index=True)
    status: Mapped[str] = mapped_column(String(16))                    # "ok" or "error"
    outcome: Mapped[Optional[str]] = mapped_column(String(80))         # gate outcome; None on error
    manual_review: Mapped[Optional[bool]] = mapped_column(Boolean)
    triage_tier: Mapped[Optional[str]] = mapped_column(String(32))
    risk_score: Mapped[Optional[float]] = mapped_column(Float)
    severity_class: Mapped[Optional[str]] = mapped_column(String(16))
    expected_multiplier: Mapped[Optional[float]] = mapped_column(Float)
    cost_low_inr: Mapped[Optional[int]] = mapped_column(Integer)
    cost_high_inr: Mapped[Optional[int]] = mapped_column(Integer)
    detection_count: Mapped[int] = mapped_column(Integer, default=0)
    result: Mapped[dict] = mapped_column(JSON)                         # the full pipeline result, exactly as returned
    model_versions: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    detections: Mapped[List["DamageDetection"]] = relationship()


class DamageDetection(Base):
    __tablename__ = "damage_detections"
    detection_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    assessment_id: Mapped[str] = mapped_column(ForeignKey("assessments.assessment_id"), index=True)
    damage_class: Mapped[str] = mapped_column(String(32))
    confidence: Mapped[float] = mapped_column(Float)
    bbox_x: Mapped[float] = mapped_column(Float)                       # top-left corner and size, as fractions of the image
    bbox_y: Mapped[float] = mapped_column(Float)
    bbox_w: Mapped[float] = mapped_column(Float)
    bbox_h: Mapped[float] = mapped_column(Float)


class AdjusterReview(Base):
    __tablename__ = "adjuster_reviews"
    review_id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    assessment_id: Mapped[str] = mapped_column(ForeignKey("assessments.assessment_id"), index=True)
    reviewer_id: Mapped[str] = mapped_column(String(64))
    decision: Mapped[str] = mapped_column(String(32))                  # one of REVIEW_DECISIONS
    override_severity: Mapped[Optional[str]] = mapped_column(String(16))
    override_cost_low_inr: Mapped[Optional[int]] = mapped_column(Integer)
    override_cost_high_inr: Mapped[Optional[int]] = mapped_column(Integer)
    override_reason: Mapped[Optional[str]] = mapped_column(Text)
    comments: Mapped[Optional[str]] = mapped_column(Text)
    reviewed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class AuditLog(Base):
    __tablename__ = "audit_logs"
    audit_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    actor: Mapped[str] = mapped_column(String(64))                     # adjuster id, or "system"
    action: Mapped[str] = mapped_column(String(64))
    entity_type: Mapped[str] = mapped_column(String(32))
    entity_id: Mapped[str] = mapped_column(String(32), index=True)
    details: Mapped[Optional[dict]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class User(Base):
    """Application users and their authentication credentials."""
    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint(
            "role IN ('admin', 'adjuster', 'viewer')",
            name="ck_users_role",
        ),
    )

    user_id: Mapped[str] = mapped_column(
        String(32), primary_key=True, default=_new_id
    )
    username: Mapped[str] = mapped_column(
        String(64), unique=True, index=True, nullable=False
    )
    password_hash: Mapped[str] = mapped_column(
        String(255), nullable=False
    )
    role: Mapped[str] = mapped_column(
        String(16), nullable=False, default="viewer"
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_now, onupdate=_now
    )
    last_login_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
