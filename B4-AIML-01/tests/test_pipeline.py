"""
Tests for the pipeline. The NB09 batch test reproduces NB10 Cell 14: the 20 images of
reports/metrics/severity/sample_estimates_v4.json must give the same box count, severity class,
risk score (+-0.0011) and cost range (+-1 INR).
"""
import json, pytest

from src.constants import DATA_DIR, REPORTS_DIR, Outcome
from src.data_ingestion.image_validator import load_rgb_image
from src.pipeline import ClaimPipeline
from src.severity.assess import assess_from_dets

CARDD = DATA_DIR / "processed" / "cardd_yolo" / "images"
KAGGLE_WHOLE = DATA_DIR / "raw" / "data1a" / "validation" / "01-whole"
NB09_BATCH = REPORTS_DIR / "metrics" / "severity" / "sample_estimates_v4.json"


@pytest.fixture(scope="module")
def pipeline():
    return ClaimPipeline()


def test_zero_boxes_gives_manual_review_and_no_cost(pipeline):
    out = assess_from_dets([], pipeline.risk_model, pipeline.severity_model)
    assert out["detection_status"] == "no_damage_detected"
    assert out["risk_assessment"] == "requires_manual_review"
    assert out["cost_estimate"] is None and out["severity_class"] is None
    assert "no_damage_detected_does_not_confirm_vehicle_is_undamaged" in out["warnings"]


@pytest.mark.parametrize("case", ["missing", "not_an_image", "tiny"])
def test_invalid_inputs_never_crash(pipeline, tmp_path, case):
    if case == "missing":
        source = tmp_path / "nope.jpg"
    elif case == "not_an_image":
        source = b"not an image"
    else:
        from PIL import Image
        import io
        buffer = io.BytesIO()
        Image.new("RGB", (10, 10), (120, 120, 120)).save(buffer, "PNG")
        source = buffer.getvalue()
    out = pipeline.assess(source)
    assert out["status"] == "ok" and out["decision"] == "advisory_only"
    assert out["gate"]["outcome"] == Outcome.INVALID_IMAGE_REQUEST_NEW_UPLOAD
    assert out["severity_assessment"] is None


def test_wrong_extension_is_accepted(pipeline, tmp_path):
    files = sorted((CARDD / "test").glob("*.jpg"))[:1]
    if not files:
        pytest.skip("CarDD images not available")
    renamed = tmp_path / "photo.txt"
    renamed.write_bytes(files[0].read_bytes())
    assert pipeline.assess(renamed)["input_check"]["valid"] is True


def test_severity_runs_only_when_the_policy_says_continue(pipeline):
    files = sorted((CARDD / "test").glob("*.jpg"))[:6] + sorted(KAGGLE_WHOLE.glob("*"))[:2]
    if not files:
        pytest.skip("images not available")
    for path in files:
        out = pipeline.assess(path)
        assert out["decision"] == "advisory_only" and out["adjuster_review_required"] is True
        assert (out["severity_assessment"] is not None) == (out["gate"]["outcome"] == Outcome.CONTINUE_TO_SEVERITY), path.name


def test_result_carries_model_versions_and_disclaimer(pipeline):
    out = pipeline.assess(b"not an image")
    for key in ("vehicle_gate_sha256", "damage_classifier_sha256", "damage_yolo_sha256",
                "risk_model_sha256", "severity_model_sha256", "ultralytics"):
        assert out["model_versions"][key]
    assert out["disclaimer"].startswith("Advisory only")


@pytest.mark.skipif(not NB09_BATCH.exists(), reason="NB09 batch file not available")
def test_matches_nb09_batch(pipeline):
    with open(NB09_BATCH) as f:
        reference = json.load(f)
    for r in reference:
        out = pipeline.assess_severity(load_rgb_image(CARDD / "val" / r["image"]))
        if r["damage_count"] == 0:
            assert out["detection_status"] == "no_damage_detected", r["image"]
            continue
        plain = out["cost_estimate"]["plain"]
        assert len(out["detections"]) == r["damage_count"], r["image"]
        assert out["severity_class"] == r["severity"], r["image"]
        assert abs(out["risk_score"] - r["risk_prob"]) < 0.0011, r["image"]
        assert abs(plain["low"] - r["cost_low_inr"]) <= 1 and abs(plain["high"] - r["cost_high_inr"]) <= 1, r["image"]