"""
Response schemas for the advisory assessment (what the API returns). They mirror, field for field, the dict
that ClaimPipeline.assess() builds (src/pipeline.py + src/severity/assess.py).

Every model rejects unknown fields (extra="forbid"): if the pipeline gains a field and this file is not
updated, validation fails in tests instead of the API silently dropping it.

The result is advisory only. There is no "approved" or "rejected" anywhere: the adjuster decides.
"""
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


# Base class: no unknown fields.
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# Result of the file checks (image_validator.validate_image).
class InputCheck(_Strict):
    valid: bool
    reason_code: Optional[str] = None            # "unreadable", "too_small", "near_uniform", ... None when valid
    message: str = ""
    width: Optional[int] = None
    height: Optional[int] = None
    gray_std: Optional[float] = None
    format: Optional[str] = None
    file_bytes: Optional[int] = None


# COCO vehicle gate signal (vehicle_gate.check_vehicle).
class VehicleSignal(_Strict):
    state: Literal["absent", "uncertain", "present"]
    vehicle_class: Optional[str] = None
    confidence: Optional[float] = None
    n_detections: int


# Damage classifier signal (damage_classifier.check_damage).
class ClassifierSignal(_Strict):
    state: Literal["damaged", "whole", "uncertain"]
    prob_damaged: float


# The gate section: the policy outcome plus every signal behind it.
class GateSection(_Strict):
    outcome: str                                  # one of constants.Outcome
    reason: str
    manual_review: bool
    vehicle: Optional[VehicleSignal] = None       # None when the image was invalid
    damage_classifier: Optional[ClassifierSignal] = None
    yolo_gate_boxes: Optional[int] = None


# One damage box. bbox is [x, y, width, height], all as fractions of the image.
class Detection(_Strict):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    class_name: str = Field(alias="class")
    confidence: float
    bbox: List[float]


# Repair cost range in INR.
class CostRange(_Strict):
    low: int
    high: int


class CostEstimate(_Strict):
    plain: CostRange
    merged: CostRange
    primary: str
    currency: str


# Severity part (src/severity/assess.py). Fields are None when no damage box was found.
class SeverityAssessment(_Strict):
    detection_status: Literal["damage_detected", "no_damage_detected"]
    risk_assessment: str                          # triage tier, or "requires_manual_review"
    detections: List[Detection]
    risk_score: Optional[float] = None
    triage_tier: Optional[Literal["low_risk_preliminary", "human_review", "priority_inspection"]] = None
    severity_class: Optional[Literal["minor", "moderate", "severe"]] = None
    severity_probs: Optional[Dict[str, float]] = None
    models_disagree: Optional[bool] = None
    expected_multiplier: Optional[float] = None
    cost_estimate: Optional[CostEstimate] = None
    cost_status: Literal["illustrative", "not_available"]
    warnings: List[str]


# Identifiers stored with every result (short SHA-256 of each model file, library versions, thresholds).
class ModelVersions(_Strict):
    vehicle_gate_sha256: str
    damage_classifier_sha256: str
    damage_yolo_sha256: str
    risk_model_sha256: str
    severity_model_sha256: str
    ultralytics: str
    risk_threshold: float
    triage_high_cut: float
    severity_model: str


# Successful run (status "ok"). severity_assessment is None unless the policy said continue_to_severity.
class AssessmentResponse(_Strict):
    status: Literal["ok"]
    decision: Literal["advisory_only"]
    adjuster_review_required: Literal[True]
    image: str
    input_check: InputCheck
    gate: GateSection
    severity_assessment: Optional[SeverityAssessment] = None
    model_versions: ModelVersions
    disclaimer: str


# A model or server failure (status "error"). Bad images are NOT errors: they come back as a normal result
# with the outcome invalid_image_request_new_upload.
class ErrorResponse(_Strict):
    status: Literal["error"]
    decision: Literal["advisory_only"]
    adjuster_review_required: Literal[True]
    image: str
    error: str
    message: str
    model_versions: ModelVersions
    disclaimer: str