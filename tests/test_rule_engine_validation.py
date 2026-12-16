import pytest

from src.constants import FraudStatus
from src.fraud.rule_engine import (StoredImage, hamming_distance, screen_claim)

SHA_A = "a" * 64
SHA_B = "b" * 64

def image(claim, image_id, sha=SHA_A, phash=None):
    return StoredImage(claim, image_id, sha, phash)

@pytest.mark.parametrize(
    "a,b",
    [
        ("", "0"),
        ("0", ""),
        ("0", "00"),
        ("xyz", "000"),
        ("g000", "0000"),
    ],
)
def test_hamming_distance_rejects_invalid_hashes(a, b):
    with pytest.raises(ValueError):
        hamming_distance(a, b)


def test_hamming_distance_is_case_insensitive():
    assert hamming_distance("ABCDEF0123456789", "abcdef0123456789") == 0


def test_invalid_sha256_does_not_create_exact_duplicate():
    result = screen_claim(
        [image("c1", "i1", sha="")],
        [image("c2", "i2", sha="")],
    )
    assert result.status == FraudStatus.NO_RULE_TRIGGERED
    assert result.signals == []


def test_malformed_sha256_does_not_create_exact_duplicate():
    result = screen_claim(
        [image("c1", "i1", sha="not-a-hash")],
        [image("c2", "i2", sha="not-a-hash")],
    )
    assert result.signals == []


def test_sha256_comparison_is_case_insensitive():
    result = screen_claim(
        [image("c1", "i1", sha="A" * 64)],
        [image("c2", "i2", sha="a" * 64)],
    )
    assert result.status == FraudStatus.REVIEW_REQUIRED
    assert result.signals[0].rule == "exact_duplicate_image"


def test_invalid_phash_does_not_create_near_duplicate():
    result = screen_claim(
        [image("c1", "i1", SHA_A, "invalid")],
        [image("c2", "i2", SHA_B, "invalid")],
    )
    assert result.status == FraudStatus.NO_RULE_TRIGGERED


def test_wrong_length_phash_is_ignored():
    result = screen_claim(
        [image("c1", "i1", SHA_A, "0000")],
        [image("c2", "i2", SHA_B, "0000")],
    )
    assert result.signals == []


def test_valid_phash_still_triggers_near_duplicate():
    result = screen_claim(
        [image("c1", "i1", SHA_A, "0000000000000000")],
        [image("c2", "i2", SHA_B, "000000000000001f")],
    )
    assert result.status == FraudStatus.REVIEW_REQUIRED
    assert result.signals[0].rule == "near_duplicate_image"
    assert result.signals[0].evidence["hamming_distance"] == 5


def test_repeated_records_do_not_duplicate_signals():
    mine = image("c1", "i1")
    other = image("c2", "i2")

    result = screen_claim(
        [mine, mine],
        [other, other],
    )

    assert len(result.signals) == 1


@pytest.mark.parametrize(
    "claim_images,other_images",
    [
        (None, []),
        ([], None),
        ("invalid", []),
        ([], "invalid"),
    ],
)
def test_invalid_image_containers_are_rejected(
    claim_images,
    other_images,
):
    with pytest.raises(TypeError):
        screen_claim(claim_images, other_images)


def test_invalid_image_record_is_rejected():
    with pytest.raises(TypeError):
        screen_claim(["not a StoredImage"], [])


def test_empty_claim_still_has_insufficient_information():
    result = screen_claim([], [])
    assert result.status == FraudStatus.INSUFFICIENT_INFORMATION
    assert result.signals == []
