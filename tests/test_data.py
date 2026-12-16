import hashlib
import json

import pytest

from src.constants import (
    INPUT_GATE_CONTRACT_PATH,
    PROJECT_ROOT,
)
from src.exception import (
    ArtifactNotFoundError,
    ChecksumMismatchError,
)
from src.utils import (
    list_images,
    read_json_file,
    resolve_path,
    sha256_file,
    verify_checksum,
)


def test_resolve_path_absolute(tmp_path):
    path = tmp_path / "sample.txt"

    assert resolve_path(path) == path.resolve()


def test_resolve_path_relative():
    path = resolve_path("configs/input_gate_contract.json")

    assert path == (PROJECT_ROOT / "configs/input_gate_contract.json").resolve()


def test_resolve_path_rejects_none():
    with pytest.raises(ValueError, match="cannot be None"):
        resolve_path(None)


def test_read_input_gate_contract():
    contract = read_json_file(INPUT_GATE_CONTRACT_PATH)

    assert isinstance(contract, dict)
    assert "vehicle_gate" in contract
    assert "damage_classifier" in contract
    assert "damage_yolo" in contract
    assert "policy" in contract


def test_vehicle_gate_artifact_checksum():
    contract = read_json_file(INPUT_GATE_CONTRACT_PATH)
    vehicle_config = contract["vehicle_gate"]

    weights_path = resolve_path(vehicle_config["weights"])

    assert weights_path.is_file()
    assert verify_checksum(
        weights_path,
        vehicle_config["sha256"],
    )


def test_sha256_file_matches_expected(tmp_path):
    path = tmp_path / "sample.txt"
    content = b"InsureClaim-Vision checksum test"
    path.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()

    assert sha256_file(path) == expected
    assert verify_checksum(path, expected)


def test_checksum_mismatch_is_rejected(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("test content", encoding="utf-8")

    wrong_checksum = "0" * 64

    with pytest.raises(ChecksumMismatchError):
        verify_checksum(path, wrong_checksum)


def test_checksum_format_is_validated(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("test content", encoding="utf-8")

    with pytest.raises(ValueError, match="64 hexadecimal"):
        verify_checksum(path, "invalid")


def test_list_images_recursive_and_extension_filtering(tmp_path):
    root = tmp_path / "images"
    nested = root / "nested"
    nested.mkdir(parents=True)

    (root / "one.jpg").write_bytes(b"image")
    (root / "two.PNG").write_bytes(b"image")
    (root / "notes.txt").write_text("not an image")
    (nested / "three.webp").write_bytes(b"image")

    images = list_images(root, recursive=True)

    assert len(images) == 3
    assert all(path.is_absolute() for path in images)
    assert images == sorted(images)
    assert {path.name for path in images} == {
    "one.jpg",
    "three.webp",
    "two.PNG",
}


def test_list_images_non_recursive(tmp_path):
    root = tmp_path / "images"
    nested = root / "nested"
    nested.mkdir(parents=True)

    (root / "one.jpg").write_bytes(b"image")
    (nested / "two.jpg").write_bytes(b"image")

    images = list_images(root, recursive=False)

    assert len(images) == 1
    assert images[0].name == "one.jpg"


def test_list_images_missing_directory(tmp_path):
    with pytest.raises(ArtifactNotFoundError):
        list_images(tmp_path / "missing")


def test_validation_whole_image_dataset_count():
    directory = resolve_path(
        "data/raw/data1a/validation/01-whole"
    )

    if not directory.is_dir():
        pytest.skip("Validation dataset is not available in this environment")

    images = list_images(directory)

    assert len(images) == 230
