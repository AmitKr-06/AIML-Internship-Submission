"""
Tests for the response schemas: every real pipeline result must fit them and survive a round trip unchanged,
and unknown fields or a decision other than "advisory_only" must be refused.
"""
import pytest
from pydantic import ValidationError

from src.constants import ALL_OUTCOMES, DATA_DIR
from src.pipeline import ClaimPipeline
from src.schemas.assessment import AssessmentResponse, ErrorResponse

CARDD_TEST = DATA_DIR / "processed" / "cardd_yolo" / "images" / "test"


@pytest.fixture(scope="module")
def results():
    pipeline = ClaimPipeline()
    files = sorted(CARDD_TEST.glob("*.jpg"))[:6]
    if not files:
        pytest.skip("CarDD images not available")
    return [pipeline.assess(p) for p in files] + [pipeline.assess(b"not an image")]


def test_real_results_fit_the_schema(results):
    for out in results:
        assert AssessmentResponse.model_validate(out).gate.outcome in ALL_OUTCOMES


def test_round_trip_loses_nothing(results):
    for out in results:
        assert AssessmentResponse.model_validate(out).model_dump(by_alias=True) == out


def test_unknown_field_and_wrong_decision_are_refused(results):
    out = results[0]
    with pytest.raises(ValidationError):
        AssessmentResponse.model_validate({**out, "new_field": 1})
    with pytest.raises(ValidationError):
        AssessmentResponse.model_validate({**out, "decision": "approved"})


def test_error_response_shape(results):
    out = results[0]
    error = {"status": "error", "decision": "advisory_only", "adjuster_review_required": True,
             "image": out["image"], "error": "processing_failed", "message": "example",
             "model_versions": out["model_versions"], "disclaimer": out["disclaimer"]}
    assert ErrorResponse.model_validate(error).error == "processing_failed"