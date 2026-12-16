"""
Request and response models of the claim endpoints (the assessment result itself is src/schemas/assessment.py).
"""
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, AwareDatetime, Field, model_validator

from src.schemas.assessment import AssessmentResponse, ErrorResponse


class ClaimCreate(BaseModel):
    claim_number: str = Field(min_length=1, max_length=64)
    customer_reference: Optional[str] = Field(
        default=None, max_length=64
    )
    vehicle_details: Optional[Dict[str, Any]] = None

    incident_at: Optional[AwareDatetime] = None
    reported_at: Optional[AwareDatetime] = None

    incident_latitude: Optional[float] = Field(
        default=None, ge=-90, le=90
    )
    incident_longitude: Optional[float] = Field(
        default=None, ge=-180, le=180
    )

    @model_validator(mode="after")
    def validate_incident_coordinates(self):
        if (
            (self.incident_latitude is None)
            != (self.incident_longitude is None)
        ):
            raise ValueError(
                "incident_latitude and incident_longitude must be "
                "provided together"
            )
        return self


class FraudMetadataIn(BaseModel):
    """Raw metadata required by the frozen fraud model."""
    Month: str
    WeekOfMonth: int = Field(ge=1, le=5, strict=True)
    Make: str
    Fault: str
    PolicyType: str
    Deductible: str
    AgeOfPolicyHolder: str
    AddressChange_Claim: str
    AgeOfVehicle: str


class FraudScreeningRecord(BaseModel):
    """One persisted fraud-screening result."""
    screening_id: str
    claim_id: str
    fraud_probability: float
    priority_band: Literal["LOW", "MEDIUM", "HIGH"]
    investigation_required: bool
    decision_threshold: float
    threshold_status: str
    automatic_rejection: bool
    human_review_required: bool
    dataset_period: str
    note: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class FraudScreeningHistoryOut(BaseModel):
    """Fraud-screening history for one claim."""
    claim_id: str
    screenings: List[FraudScreeningRecord]


class ImageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    image_id: str
    claim_id: str
    original_filename: str
    sha256: str
    file_bytes: int
    width: Optional[int] = None
    height: Optional[int] = None
    uploaded_at: datetime


class ClaimOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    claim_id: str
    claim_number: str
    customer_reference: Optional[str] = None
    vehicle_details: Optional[Dict[str, Any]] = None

    incident_at: Optional[datetime] = None
    reported_at: Optional[datetime] = None
    incident_latitude: Optional[float] = None
    incident_longitude: Optional[float] = None

    status: str
    created_at: datetime
    images: List[ImageOut]


# Body of POST /claims/{id}/assess. Without image_id the latest uploaded image is used.
class AssessIn(BaseModel):
    image_id: Optional[str] = None


# One stored assessment: the database ids plus the full pipeline result.
class AssessmentRecord(BaseModel):
    assessment_id: str
    claim_id: str
    image_id: str
    created_at: datetime
    result: Union[AssessmentResponse, ErrorResponse]


# The adjuster's decision. Overrides are separate fields, never a change to the model output.
class ReviewIn(BaseModel):
    decision: Literal["approve", "reject", "escalate", "request_more_info"]
    comments: Optional[str] = Field(default=None, max_length=2000)
    override_severity: Optional[Literal["minor", "moderate", "severe"]] = None
    override_cost_low_inr: Optional[int] = Field(default=None, ge=0)
    override_cost_high_inr: Optional[int] = Field(default=None, ge=0)
    override_reason: Optional[str] = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def _low_not_above_high(self):
        low, high = self.override_cost_low_inr, self.override_cost_high_inr
        if low is not None and high is not None and low > high:
            raise ValueError("override_cost_low_inr must not be above override_cost_high_inr")
        return self


class ReviewOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    review_id: str
    assessment_id: str
    reviewer_id: str
    decision: str
    override_severity: Optional[str] = None
    override_cost_low_inr: Optional[int] = None
    override_cost_high_inr: Optional[int] = None
    override_reason: Optional[str] = None
    comments: Optional[str] = None
    reviewed_at: datetime

# One rule that fired. evidence tells the adjuster where to look.
class FraudSignalOut(BaseModel):
    rule: str
    description: str
    evidence: Dict[str, Any]


class FraudScreeningOut(BaseModel):
    claim_id: str
    status: str                          # no_rule_triggered | review_required | insufficient_information
    signals: List[FraudSignalOut]
    note: str


class LoginIn(BaseModel):
    """Username and password submitted to the login endpoint."""
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=72)


class TokenOut(BaseModel):
    """JWT access token returned after successful authentication."""
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


class UserOut(BaseModel):
    """Safe user representation; never exposes password hashes."""
    model_config = ConfigDict(from_attributes=True)

    user_id: str
    username: str
    role: Literal["admin", "adjuster", "viewer"]
    is_active: bool
    created_at: datetime
