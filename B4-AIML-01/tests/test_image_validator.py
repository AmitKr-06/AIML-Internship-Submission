import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.constants import REPORTS_DIR, DATA_DIR
from src.exception import InvalidImageError
from src.data_ingestion.image_validator import (REASON_NEAR_UNIFORM, REASON_TOO_SMALL, 
                                                REASON_UNREADABLE, require_valid_image, validate_image)

LIMITS = dict(min_side=64, min_gray_std=3.0)      # the frozen contract values


def _save(tmp_path, name, img):
    p = tmp_path / name
    img.save(p)
    return p


def _textured(size=(640, 480), seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(base)


def test_normal_image_is_valid(tmp_path):
    r = validate_image(_save(tmp_path, "ok.jpg", _textured()), **LIMITS)
    assert r.valid and r.reason_code is None
    assert (r.width, r.height) == (640, 480)


def test_corrupt_file_is_unreadable(tmp_path):
    p = tmp_path / "corrupt.jpg"
    p.write_bytes(np.random.default_rng(1).bytes(5000))
    r = validate_image(p, **LIMITS)
    assert not r.valid and r.reason_code == REASON_UNREADABLE


def test_empty_file_is_unreadable(tmp_path):
    p = tmp_path / "empty.jpg"
    p.write_bytes(b"")
    assert validate_image(p, **LIMITS).reason_code == REASON_UNREADABLE


def test_missing_file_is_unreadable(tmp_path):
    assert validate_image(tmp_path / "nope.jpg", **LIMITS).reason_code == REASON_UNREADABLE


def test_truncated_jpeg_is_unreadable(tmp_path):
    buf = io.BytesIO()
    _textured().save(buf, format="JPEG")
    p = tmp_path / "trunc.jpg"
    p.write_bytes(buf.getvalue()[: len(buf.getvalue()) // 3])
    assert validate_image(p, **LIMITS).reason_code == REASON_UNREADABLE


def test_tiny_image_is_too_small(tmp_path):
    r = validate_image(_save(tmp_path, "tiny.jpg", Image.new("RGB", (10, 10), (120, 120, 120))), **LIMITS)
    assert r.reason_code == REASON_TOO_SMALL


@pytest.mark.parametrize("w,h,expected", [(64, 64, True), (63, 500, False), (500, 63, False), (64, 500, True)])
def test_min_side_boundary(tmp_path, w, h, expected):
    p = _save(tmp_path, "b.png", _textured((w, h)))
    assert validate_image(p, **LIMITS).valid is expected


def test_black_image_is_near_uniform(tmp_path):
    r = validate_image(_save(tmp_path, "black.jpg", Image.new("RGB", (640, 480), (0, 0, 0))), **LIMITS)
    assert r.reason_code == REASON_NEAR_UNIFORM and r.gray_std < 1


def test_white_image_is_near_uniform(tmp_path):
    r = validate_image(_save(tmp_path, "white.jpg", Image.new("RGB", (640, 480), (255, 255, 255))), **LIMITS)
    assert r.reason_code == REASON_NEAR_UNIFORM


def test_size_is_checked_before_uniformity(tmp_path):
    r = validate_image(_save(tmp_path, "tiny_black.png", Image.new("RGB", (10, 10), (0, 0, 0))), **LIMITS)
    assert r.reason_code == REASON_TOO_SMALL


@pytest.mark.parametrize("mode", ["L", "RGBA", "P"])
def test_other_color_modes_are_valid(tmp_path, mode):
    img = _textured((200, 200)).convert("L" if mode == "L" else "RGB")
    if mode == "RGBA":
        img = img.convert("RGBA")
    if mode == "P":
        img = img.convert("P")
    assert validate_image(_save(tmp_path, f"m_{mode}.png", img), **LIMITS).valid


def test_bytes_input(tmp_path):
    buf = io.BytesIO()
    _textured().save(buf, format="JPEG")
    assert validate_image(buf.getvalue(), **LIMITS).valid
    assert validate_image(b"not an image", **LIMITS).reason_code == REASON_UNREADABLE


def test_require_valid_image_raises(tmp_path):
    with pytest.raises(InvalidImageError):
        require_valid_image(tmp_path / "nope.jpg", **LIMITS)
    assert require_valid_image(_save(tmp_path, "ok.png", _textured()), **LIMITS).valid


def test_defaults_come_from_the_contract(tmp_path):
    # no explicit limits: values come from configs/input_gate_contract.json (min_side 64, min_gray_std 3.0)
    assert validate_image(_save(tmp_path, "ok.png", _textured())).valid
    assert validate_image(_save(tmp_path, "t.png", Image.new("RGB", (10, 10), (9, 9, 9)))).reason_code == REASON_TOO_SMALL


# Parity with NB11 outputs (skipped when the notebook files are not present)
EDGE = REPORTS_DIR / "metrics" / "input_gate" / "edge_cases"
FOGGY = DATA_DIR / "raw" / "coco2017" / "val2017" / "000000496409.jpg"


@pytest.mark.skipif(not EDGE.exists(), reason="NB11 edge-case images not available")
def test_parity_with_nb11_edge_cases():
    expected = {"black.jpg": REASON_NEAR_UNIFORM, "corrupt.jpg": REASON_UNREADABLE,
                "tiny.jpg": REASON_TOO_SMALL, "noise.jpg": None}     # noise passes validation; the vehicle gate rejects it
    for name, reason in expected.items():
        assert validate_image(EDGE / name, **LIMITS).reason_code == reason, name


@pytest.mark.skipif(not FOGGY.exists(), reason="COCO image not available")
def test_parity_foggy_photo_is_valid_at_final_threshold():
    r = validate_image(FOGGY, **LIMITS)
    assert r.valid and 5.0 < r.gray_std < 6.0       # measured 5.4 in NB11