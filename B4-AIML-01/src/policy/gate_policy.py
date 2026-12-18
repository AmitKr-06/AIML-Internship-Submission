"""
Input-gate policy: combines all signals into ONE outcome (NB11, Cells 26-29, policy v3).

All signals run first and every stage is recorded; this function only decides.
Inputs:
  validation  result of image_validator.validate_image()
  vehicle     result of vehicle_gate.check_vehicle()          (None when the image is invalid)
  damage      result of damage_classifier.check_damage()      (None when the image is invalid)
  boxes       result of yolo_predictor.detect_for_gate()      (gate profile, list of boxes)

Rules, in this order:
  1. invalid image                                  -> invalid_image_request_new_upload
  2. no vehicle found:
       a strong damage signal exists (classifier prob >= absent_dc_prob or any box conf >= absent_box_conf)
                                                    -> manual_review_no_vehicle_but_damage_signal
       otherwise                                    -> request_suitable_vehicle_image
  3. vehicle uncertain                              -> manual_review
  4. classifier damaged + boxes                     -> continue_to_severity
     classifier whole   + boxes                     -> model_disagreement_manual_review
     classifier damaged + no boxes                  -> detection_uncertainty_manual_review
     classifier whole   + no boxes                  -> no_damage_detected_manual_review (a "whole" call never clears)
     classifier uncertain                           -> classifier_uncertain_manual_review

The numbers (absent_dc_prob, absent_box_conf, allow_no_damage_autoclear, outcomes_without_review)
come from the contract (policy section). The final decision on a claim is always the adjuster's.

Run standalone:
    python -m src.policy.gate_policy
"""
from dataclasses import dataclass
from typing import Dict, List, Optional

from src.classification.damage_classifier import DamageClassifierResult
from src.config import get_config
from src.constants import ClassifierState, Outcome, VehicleState
from src.data_ingestion.image_validator import ImageValidationResult
from src.vehicle.vehicle_gate import VehicleGateResult


# What the policy returns for one image.
@dataclass(frozen=True)
class PolicyDecision:
    outcome: str              # one of constants.Outcome
    reason: str               # short sentence stored with the decision
    manual_review: bool       # True when the outcome is not in the contract's outcomes_without_review
    would_autoclear: bool     # classifier whole and no boxes (never acted on unless the contract allows it)


# Decides the outcome for one image from the recorded signals.
def decide(validation: ImageValidationResult, vehicle: Optional[VehicleGateResult],
           damage: Optional[DamageClassifierResult], boxes: Optional[List[Dict]]) -> PolicyDecision:
    policy = get_config().policy

    def result(outcome: str, reason: str, would_autoclear: bool = False) -> PolicyDecision:
        return PolicyDecision(outcome, reason, outcome not in policy.outcomes_without_review, would_autoclear)

    # 1. invalid image: no model result is needed
    if not validation.valid:
        return result(Outcome.INVALID_IMAGE_REQUEST_NEW_UPLOAD, validation.message)

    has_boxes = len(boxes) > 0

    # 2. no vehicle found: only a strong damage signal overrides it
    if vehicle.state == VehicleState.ABSENT:
        strong = damage.prob_damaged >= policy.absent_dc_prob or any(b["conf"] >= policy.absent_box_conf for b in boxes)
        if not strong:
            return result(Outcome.REQUEST_SUITABLE_VEHICLE_IMAGE,
                          "No vehicle and no strong damage signal from classifier or YOLO")
        return result(Outcome.MANUAL_REVIEW_NO_VEHICLE_BUT_DAMAGE_SIGNAL,
                      "COCO gate found no vehicle, but classifier/YOLO give a damage signal")

    # 3. vehicle detector unsure
    if vehicle.state == VehicleState.UNCERTAIN:
        return result(Outcome.MANUAL_REVIEW, "Vehicle detector uncertain")

    # 4. vehicle present: compare classifier and YOLO
    if damage.state == ClassifierState.DAMAGED and has_boxes:
        return result(Outcome.CONTINUE_TO_SEVERITY, "Classifier damaged and YOLO boxes found")
    if damage.state == ClassifierState.WHOLE and has_boxes:
        return result(Outcome.MODEL_DISAGREEMENT_MANUAL_REVIEW, "Classifier whole but YOLO found damage")
    if damage.state == ClassifierState.DAMAGED and not has_boxes:
        return result(Outcome.DETECTION_UNCERTAINTY_MANUAL_REVIEW, "Classifier damaged but no YOLO boxes")
    if damage.state == ClassifierState.WHOLE and not has_boxes:
        outcome = Outcome.NO_DAMAGE_SUSPECTED if policy.allow_no_damage_autoclear else Outcome.NO_DAMAGE_DETECTED_MANUAL_REVIEW
        return result(outcome, "Classifier whole, no boxes (a whole call never clears by default)", would_autoclear=True)
    return result(Outcome.CLASSIFIER_UNCERTAIN_MANUAL_REVIEW, "Classifier in uncertain band")


# Standalone check: runs all signals, then the policy, on a few real images.
# Run with: python -m src.policy.gate_policy
if __name__ == "__main__":
    import torch

    from src.classification.damage_classifier import check_damage, load_damage_classifier
    from src.constants import DATA_DIR
    from src.data_ingestion.image_validator import load_rgb_image, validate_image
    from src.detection.yolo_predictor import detect_for_gate, load_damage_model
    from src.preprocessing.transforms import build_classifier_transform
    from src.vehicle.vehicle_gate import check_vehicle, load_vehicle_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vehicle_model, classifier, yolo = load_vehicle_model(), load_damage_classifier(device), load_damage_model()
    transform = build_classifier_transform()

    cardd = sorted((DATA_DIR / "processed" / "cardd_yolo" / "images" / "test").glob("*.jpg"))[:3]
    whole = sorted((DATA_DIR / "raw" / "data1a" / "validation" / "01-whole").glob("*"))[:2]
    for path in cardd + whole:
        validation = validate_image(path)
        if validation.valid:
            image = load_rgb_image(path)
            vehicle = check_vehicle(image, vehicle_model)
            damage = check_damage(image, classifier, transform)
            boxes = detect_for_gate(image, yolo)
        else:
            vehicle = damage = boxes = None
        print(f"{path.name:12} -> {decide(validation, vehicle, damage, boxes)}")