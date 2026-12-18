"""
Tests for the vehicle gate.
The state rule needs no model; the other tests load the real COCO model from the contract.
"""
import numpy as np
import pytest
from PIL import Image

from src.constants import DATA_DIR, VehicleState
from src.data_ingestion.image_validator import load_rgb_image
from src.vehicle.vehicle_gate import check_vehicle, load_vehicle_model, vehicle_state

CARDD_TEST = DATA_DIR / "processed" / "cardd_yolo" / "images" / "test"


@pytest.fixture(scope="module")
def model():
    return load_vehicle_model()


def test_no_confidence_means_absent():
    assert vehicle_state(None, 0.30) == VehicleState.ABSENT


@pytest.mark.parametrize("conf,expected", [
    (0.20, VehicleState.UNCERTAIN),
    (0.299, VehicleState.UNCERTAIN),
    (0.30, VehicleState.PRESENT),
    (0.95, VehicleState.PRESENT),
])
def test_state_boundaries(conf, expected):
    assert vehicle_state(conf, 0.30) == expected


def test_grey_image_has_no_vehicle(model):
    grey = Image.fromarray(np.full((480, 640, 3), 128, dtype=np.uint8))
    r = check_vehicle(grey, model)
    assert r.state == VehicleState.ABSENT
    assert r.vehicle_class is None and r.confidence is None and r.n_detections == 0


def test_real_images_give_consistent_results(model):
    files = sorted(CARDD_TEST.glob("*.jpg"))[:5]
    if not files:
        pytest.skip("CarDD test images not available")
    for p in files:
        r = check_vehicle(load_rgb_image(p), model)
        assert r.state in (VehicleState.ABSENT, VehicleState.UNCERTAIN, VehicleState.PRESENT)
        if r.state == VehicleState.ABSENT:
            assert r.vehicle_class is None and r.n_detections == 0
        else:
            assert r.vehicle_class in {"car", "motorcycle", "bus", "truck"}
            assert 0.20 <= r.confidence <= 1.0 and r.n_detections >= 1