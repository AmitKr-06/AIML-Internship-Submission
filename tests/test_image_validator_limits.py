import io
import numpy as np
from PIL import Image

from src.data_ingestion.image_validator import (REASON_FILE_TOO_LARGE, REASON_IMAGE_TOO_LARGE, 
                                                REASON_UNSUPPORTED_FORMAT, load_rgb_image, validate_image)

LIM = dict(min_side=64, min_gray_std=3.0, max_bytes=25 * 2**20, max_pixels=60_000_000,
           allowed_formats=("JPEG", "MPO", "PNG", "WEBP", "BMP"))


def _noise(fmt="JPEG", size=(200, 200)):
    arr = np.random.default_rng(0).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


def test_file_too_large_by_bytes():
    r = validate_image(_noise(), **{**LIM, "max_bytes": 100})
    assert r.reason_code == REASON_FILE_TOO_LARGE


def test_image_too_large_by_pixels_before_decode():
    r = validate_image(_noise(), **{**LIM, "max_pixels": 1000})
    assert r.reason_code == REASON_IMAGE_TOO_LARGE and r.width == 200


def test_gif_is_unsupported():
    r = validate_image(_noise("GIF"), **LIM)
    assert r.reason_code == REASON_UNSUPPORTED_FORMAT


def test_wrong_extension_is_accepted(tmp_path):
    p = tmp_path / "photo.jpg"
    p.write_bytes(_noise("PNG"))
    assert validate_image(p, **LIM).valid


def test_bytesio_is_rewound_and_reusable():
    buf = io.BytesIO(_noise())
    assert validate_image(buf, **LIM).valid
    assert buf.tell() == 0
    assert validate_image(buf, **LIM).valid


def test_result_to_dict_has_reason_and_format():
    d = validate_image(_noise(), **LIM).to_dict()
    assert d["valid"] and d["format"] == "JPEG"


def test_load_rgb_image_converts_grayscale():
    buf = io.BytesIO()
    Image.new("L", (100, 100), 128).save(buf, "PNG")
    assert load_rgb_image(buf).mode == "RGB"


def test_load_rgb_image_applies_exif_rotation(tmp_path):
    im = Image.new("RGB", (100, 50), (200, 50, 50))
    exif = Image.Exif()
    exif[0x0112] = 6                      # rotate 90
    p = tmp_path / "rot.jpg"
    im.save(p, exif=exif)
    assert load_rgb_image(p).size == (50, 100)