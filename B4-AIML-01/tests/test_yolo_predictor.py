"""
Tests for the damage YOLO predictor.
Fake-model tests check the box conversion and which settings reach predict().
Real-model tests use the contract weights. The parity test compares with the NB10 cache
(reports/metrics/pred_cache_val.json), the same comparison as NB10 Cell 10.
"""
import json

import numpy as np
import pytest
from PIL import Image

from src.config import get_config
from src.constants import DATA_DIR, REPORTS_DIR
from src.data_ingestion.image_validator import load_rgb_image
from src.detection.yolo_predictor import detect_damage, detect_for_gate, detect_for_severity, load_damage_model

CARDD_VAL = DATA_DIR / "processed" / "cardd_yolo" / "images" / "val"
NB10_CACHE = REPORTS_DIR / "metrics" / "pred_cache_val.json"
IMAGE = Image.new("RGB", (400, 200))


# A stand-in for one Ultralytics box and for the model, so no weights are needed.
class FakeBox:
    def __init__(self, cls, conf, xyxy):
        self.cls, self.conf, self.xyxy = np.array([cls]), np.array([conf]), np.array([xyxy])


class FakeModel:
    def __init__(self, boxes):
        self.boxes, self.settings = boxes, None

    def predict(self, image, **settings):
        self.settings = settings
        return [type("Result", (), {"boxes": self.boxes})()]


@pytest.fixture(scope="module")
def model():
    return load_damage_model()


def test_box_is_normalised_and_centre_based():
    box = detect_damage(IMAGE, FakeModel([FakeBox(3, 0.8, [100, 50, 300, 150])]), conf=0.3)[0]
    assert box["cls"] == 3 and abs(box["conf"] - 0.8) < 1e-9
    assert (box["x"], box["y"], box["w"], box["h"]) == (0.5, 0.5, 0.5, 0.5)


def test_no_boxes_gives_empty_list():
    assert detect_damage(IMAGE, FakeModel([]), conf=0.3) == []


def test_iou_is_left_out_when_not_given():
    fake = FakeModel([])
    detect_damage(IMAGE, fake, conf=0.3)
    assert fake.settings == {"conf": 0.3, "verbose": False}


def test_iou_is_passed_when_given():
    fake = FakeModel([])
    detect_damage(IMAGE, fake, conf=0.25, iou=0.45)
    assert fake.settings == {"conf": 0.25, "iou": 0.45, "verbose": False}


def test_gate_profile_uses_contract_values():
    fake, cfg = FakeModel([]), get_config().damage_yolo
    detect_for_gate(IMAGE, fake)
    assert fake.settings["conf"] == cfg.conf and fake.settings["iou"] == cfg.iou


def test_severity_profile_has_conf_only():
    severity = get_config().severity_and_cost
    if severity is None:
        pytest.skip("contract has no severity_and_cost section yet")
    fake = FakeModel([])
    detect_for_severity(IMAGE, fake)
    assert fake.settings == {"conf": severity.yolo_conf, "verbose": False}


def test_real_boxes_are_valid(model):
    files = sorted(CARDD_VAL.glob("*.jpg"))[:5]
    if not files:
        pytest.skip("CarDD val images not available")
    min_conf = get_config().damage_yolo.conf
    for path in files:
        for box in detect_for_gate(load_rgb_image(path), model):
            assert 0 <= box["cls"] <= 5 and box["conf"] >= min_conf
            assert 0 <= box["x"] <= 1 and 0 <= box["y"] <= 1 and 0 < box["w"] <= 1 and 0 < box["h"] <= 1


@pytest.mark.skipif(not NB10_CACHE.exists(), reason="NB10 cache not available")
def test_severity_profile_matches_nb10_cache(model):
    severity = get_config().severity_and_cost
    if severity is None:
        pytest.skip("contract has no severity_and_cost section yet")

    if not CARDD_VAL.is_dir():
        pytest.skip("CarDD validation images are not available")

    with open(NB10_CACHE, encoding="utf-8") as f:
        cache = {item["image"]: item["pred"] for item in json.load(f)}

    files = [
        p for p in sorted(CARDD_VAL.glob("*.jpg"))
        if p.name in cache
    ][:20]

    if not files:
        pytest.skip("No CarDD validation images match the NB10 cache")

    for path in files:
        cached = sorted(
            [d for d in cache[path.name] if d["conf"] >= severity.yolo_conf],
            key=lambda d: -d["conf"],
        )
        live = sorted(
            detect_for_severity(load_rgb_image(path), model),
            key=lambda d: -d["conf"],
        )

        assert len(live) == len(cached), path.name

        for a, b in zip(cached, live):
            assert a["cls"] == b["cls"], path.name
            assert abs(a["conf"] - b["conf"]) < 0.01, path.name
            assert all(abs(a[k] - b[k]) < 0.01 for k in "xywh"), path.name