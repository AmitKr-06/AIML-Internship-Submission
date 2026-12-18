"""
Tests for the gate policy.
Branch tests need no models: the signals are built by hand. The parity test feeds the signals saved by NB11
(reports/metrics/input_gate/integrated_gate_predictions.csv, 1848 images) into decide() and compares the outcome.
"""
import pandas as pd
import pytest

from src.classification.damage_classifier import DamageClassifierResult
from src.config import get_config
from src.constants import ALL_OUTCOMES, REPORTS_DIR, Outcome
from src.data_ingestion.image_validator import ImageValidationResult
from src.policy.gate_policy import decide
from src.vehicle.vehicle_gate import VehicleGateResult

NB11_DECISIONS = REPORTS_DIR / "metrics" / "input_gate" / "integrated_gate_predictions.csv"
POLICY = get_config().policy
VALID = ImageValidationResult(True)


def vehicle(state):
    return VehicleGateResult(state, None, None, 0)


def damage(state, prob):
    return DamageClassifierResult(state, prob)


def boxes(*confs):
    return [{"conf": c} for c in confs]


INVALID = ImageValidationResult(False, "too_small", "Image too small: 10x10")


@pytest.mark.parametrize("args,outcome,manual_review", [
    ((INVALID, None, None, None),                                      Outcome.INVALID_IMAGE_REQUEST_NEW_UPLOAD, False),
    ((VALID, vehicle("absent"), damage("whole", 0.10), []),            Outcome.REQUEST_SUITABLE_VEHICLE_IMAGE, False),
    ((VALID, vehicle("absent"), damage("uncertain", POLICY.absent_dc_prob), []),
                                                                       Outcome.MANUAL_REVIEW_NO_VEHICLE_BUT_DAMAGE_SIGNAL, True),
    ((VALID, vehicle("absent"), damage("whole", 0.10), boxes(POLICY.absent_box_conf)),
                                                                       Outcome.MANUAL_REVIEW_NO_VEHICLE_BUT_DAMAGE_SIGNAL, True),
    ((VALID, vehicle("absent"), damage("whole", 0.10), boxes(POLICY.absent_box_conf - 0.01)),
                                                                       Outcome.REQUEST_SUITABLE_VEHICLE_IMAGE, False),
    ((VALID, vehicle("uncertain"), damage("damaged", 0.90), boxes(0.9)), Outcome.MANUAL_REVIEW, True),
    ((VALID, vehicle("present"), damage("damaged", 0.90), boxes(0.5)), Outcome.CONTINUE_TO_SEVERITY, False),
    ((VALID, vehicle("present"), damage("whole", 0.05), boxes(0.5)),   Outcome.MODEL_DISAGREEMENT_MANUAL_REVIEW, True),
    ((VALID, vehicle("present"), damage("damaged", 0.90), []),         Outcome.DETECTION_UNCERTAINTY_MANUAL_REVIEW, True),
    ((VALID, vehicle("present"), damage("whole", 0.05), []),           Outcome.NO_DAMAGE_DETECTED_MANUAL_REVIEW, True),
    ((VALID, vehicle("present"), damage("uncertain", 0.50), boxes(0.5)), Outcome.CLASSIFIER_UNCERTAIN_MANUAL_REVIEW, True),
])
def test_branch(args, outcome, manual_review):
    result = decide(*args)
    assert result.outcome == outcome and result.outcome in ALL_OUTCOMES
    assert result.manual_review is manual_review


def test_a_whole_call_never_clears():
    assert POLICY.allow_no_damage_autoclear is False


def test_whole_without_boxes_is_flagged_would_autoclear():
    assert decide(VALID, vehicle("present"), damage("whole", 0.05), []).would_autoclear is True


@pytest.mark.skipif(not NB11_DECISIONS.exists(), reason="NB11 decisions not available")
def test_matches_nb11_saved_decisions():
    df = pd.read_csv(NB11_DECISIONS)
    wrong = []
    for _, row in df.iterrows():
        if row["outcome"] == Outcome.INVALID_IMAGE_REQUEST_NEW_UPLOAD:
            got = decide(ImageValidationResult(False, "invalid", str(row["reason"])), None, None, None)
        else:
            n = int(row["n_boxes"])
            got = decide(VALID, vehicle(row["vehicle_state"]), damage(row["dc_state"], float(row["dc_prob"])),
                         boxes(*([float(row["max_box_conf"])] * n)) if n else [])
        expected = (row["outcome"], bool(row["manual_review"]), bool(row["would_autoclear"]))
        if (got.outcome, got.manual_review, got.would_autoclear) != expected:
            wrong.append((row["path"], expected[0], got.outcome))
    assert not wrong, f"{len(wrong)} of {len(df)} differ, first: {wrong[:3]}"