"""
API tests with FastAPI's TestClient. The real models load once for the whole module (about 20 seconds).

Authentication: /api/v1/models needs any valid bearer token and /api/v1/assess needs an admin or adjuster token.
The test users live in the isolated in-memory SQLite database (see conftest.py); /api/v1/health and /metrics stay public.
"""
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app
from src.constants import ALL_OUTCOMES, DATA_DIR, Outcome
from src.schemas.assessment import AssessmentResponse

CARDD_TEST = DATA_DIR / "processed" / "cardd_yolo" / "images" / "test"

# Filled with bearer-token headers by the client fixture below.
ADJUSTER: dict = {}
VIEWER: dict = {}


# Entering the "with" block runs the startup that loads the models.
@pytest.fixture(scope="module")
def client(seed_users):
    with TestClient(app) as test_client:
        _, headers = seed_users(test_client.app.state.session_factory)
        ADJUSTER.update(headers["adjuster"])
        VIEWER.update(headers["viewer"])
        yield test_client


def _upload(data: bytes, name: str = "photo.jpg"):
    return {"file": (name, data, "image/jpeg")}


def test_health(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200 and response.json() == {"status": "ok", "models_loaded": True}


def test_models_lists_versions(client):
    body = client.get("/api/v1/models", headers=VIEWER).json()
    assert body["model_versions"]["damage_yolo_sha256"] and body["model_versions"]["risk_threshold"] > 0


def test_assess_a_real_image(client):
    files = sorted(CARDD_TEST.glob("*.jpg"))[:1]
    if not files:
        pytest.skip("CarDD images not available")
    response = client.post("/api/v1/assess", files=_upload(files[0].read_bytes(), files[0].name), headers=ADJUSTER)
    assert response.status_code == 200
    body = AssessmentResponse.model_validate(response.json())
    assert body.decision == "advisory_only" and body.gate.outcome in ALL_OUTCOMES
    assert body.image == files[0].name and response.headers["X-Request-ID"]


def test_tiny_image_is_a_normal_result(client):
    buffer = io.BytesIO()
    Image.new("RGB", (10, 10), (120, 120, 120)).save(buffer, "PNG")
    response = client.post("/api/v1/assess", files=_upload(buffer.getvalue(), "tiny.png"), headers=ADJUSTER)
    assert response.status_code == 200
    assert response.json()["gate"]["outcome"] == Outcome.INVALID_IMAGE_REQUEST_NEW_UPLOAD


def test_text_file_is_a_normal_result(client):
    response = client.post("/api/v1/assess", files=_upload(b"hello", "notes.txt"), headers=ADJUSTER)
    assert response.status_code == 200
    assert response.json()["gate"]["outcome"] == Outcome.INVALID_IMAGE_REQUEST_NEW_UPLOAD


def test_missing_file_field_is_422(client):
    assert client.post("/api/v1/assess", headers=ADJUSTER).status_code == 422


def test_oversized_upload_is_413_and_service_keeps_working(client):
    original = client.app.state.max_bytes
    client.app.state.max_bytes = 1000
    try:
        assert client.post("/api/v1/assess", files=_upload(b"x" * 5000), headers=ADJUSTER).status_code == 413
    finally:
        client.app.state.max_bytes = original
    assert client.post("/api/v1/assess", files=_upload(b"hello"), headers=ADJUSTER).status_code == 200


def test_request_id_is_echoed(client):
    assert client.get("/api/v1/health", headers={"X-Request-ID": "abc"}).headers["X-Request-ID"] == "abc"


def test_pipeline_failure_is_500(client, monkeypatch):
    pipeline = client.app.state.pipeline
    failure = {"status": "error", "decision": "advisory_only", "adjuster_review_required": True, "image": "upload",
               "error": "processing_failed", "message": "boom", "model_versions": pipeline.versions, "disclaimer": "x"}
    monkeypatch.setattr(pipeline, "assess", lambda data: failure)
    response = client.post("/api/v1/assess", files=_upload(b"hello"), headers=ADJUSTER)
    assert response.status_code == 500 and response.json()["error"] == "processing_failed"


def test_metrics_endpoint_exposes_prometheus_metrics(client):
    response = client.get("/metrics")

    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]
    assert "# HELP insureclaim_http_requests_total" in response.text
    assert "# TYPE insureclaim_http_requests_total counter" in response.text
    assert "# TYPE insureclaim_http_request_duration_seconds histogram" in response.text


def test_health_requests_are_recorded_in_metrics(client):
    health_response = client.get("/api/v1/health")
    assert health_response.status_code == 200

    metrics_response = client.get("/metrics")
    assert metrics_response.status_code == 200

    health_samples = [
        line
        for line in metrics_response.text.splitlines()
        if line.startswith("insureclaim_http_requests_total{")
        and 'endpoint="/api/v1/health"' in line
        and 'method="GET"' in line
        and 'status_code="200"' in line
    ]

    assert health_samples, "Health request was not recorded in Prometheus metrics."
    assert float(health_samples[0].rsplit(" ", 1)[1]) >= 1

    assert 'endpoint="/metrics"' not in metrics_response.text