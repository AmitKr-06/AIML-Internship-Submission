"""
Tests for the fraud rule engine: pure rules, no models or database.
"""
from datetime import datetime, timedelta, timezone
from src.constants import FraudStatus
from src.fraud.rule_engine import StoredImage, FraudRuleConfig, hamming_distance, screen_claim

SHA_A, SHA_B = "a" * 64, "b" * 64


def image(claim, image_id, sha=SHA_A, phash=None):
    return StoredImage(claim, image_id, sha, phash)


def test_hamming_distance():
    assert hamming_distance("0000000000000000", "0000000000000000") == 0
    assert hamming_distance("0000000000000000", "0000000000000001") == 1
    assert hamming_distance("0000000000000000", "ffffffffffffffff") == 64


def test_claim_without_images_has_insufficient_information():
    result = screen_claim([], [image("c2", "i2")])
    assert result.status == FraudStatus.INSUFFICIENT_INFORMATION and result.signals == []


def test_no_other_claims_triggers_nothing():
    assert screen_claim([image("c1", "i1")], []).status == FraudStatus.NO_RULE_TRIGGERED


def test_exact_duplicate_in_another_claim_is_a_signal():
    result = screen_claim([image("c1", "i1", SHA_A)], [image("c2", "i2", SHA_A)])
    assert result.status == FraudStatus.REVIEW_REQUIRED
    assert result.signals[0].rule == "exact_duplicate_image"
    assert result.signals[0].evidence["other_claim_id"] == "c2"


def test_near_duplicate_threshold():
    base = "0000000000000000"
    close = "000000000000001f"          # 5 bits different
    far = "000000000000003f"            # 6 bits different
    assert screen_claim([image("c1", "i1", SHA_A, base)], [image("c2", "i2", SHA_B, close)]).signals[0].evidence["hamming_distance"] == 5
    assert screen_claim([image("c1", "i1", SHA_A, base)], [image("c2", "i2", SHA_B, far)]).status == FraudStatus.NO_RULE_TRIGGERED


def test_missing_phash_is_never_a_near_duplicate():
    result = screen_claim([image("c1", "i1", SHA_A, None)], [image("c2", "i2", SHA_B, "0000000000000000")])
    assert result.status == FraudStatus.NO_RULE_TRIGGERED


def test_images_of_the_same_claim_are_ignored():
    assert screen_claim([image("c1", "i1", SHA_A)], [image("c1", "i2", SHA_A)]).status == FraudStatus.NO_RULE_TRIGGERED


def test_result_says_it_is_not_a_fraud_probability():
    assert "not a fraud probability" in screen_claim([image("c1", "i1")], []).note



UTC = timezone.utc


def test_timestamp_rules_detect_report_before_incident():
    result = screen_claim(
        [],
        [],
        incident_at=datetime(2026, 12, 15, 10, tzinfo=UTC),
        reported_at=datetime(2026, 12, 15, 9, tzinfo=UTC),
    )

    assert result.status == FraudStatus.REVIEW_REQUIRED
    assert "reported_before_incident" in {
        s.rule for s in result.signals
    }


def test_reporting_delay_boundary():
    incident = datetime(2026, 12, 10, tzinfo=UTC)

    at_boundary = screen_claim(
        [], [],
        incident_at=incident,
        reported_at=incident + timedelta(hours=72),
    )
    above_boundary = screen_claim(
        [], [],
        incident_at=incident,
        reported_at=incident + timedelta(hours=72, seconds=1),
    )

    assert "excessive_reporting_delay" not in {
        s.rule for s in at_boundary.signals
    }
    assert "excessive_reporting_delay" in {
        s.rule for s in above_boundary.signals
    }


def test_future_report_timestamp_boundary():
    created = datetime(2026, 12, 15, 10, tzinfo=UTC)

    at_boundary = screen_claim(
        [], [],
        created_at=created,
        reported_at=created + timedelta(minutes=15),
    )
    beyond_boundary = screen_claim(
        [], [],
        created_at=created,
        reported_at=created + timedelta(minutes=15, seconds=1),
    )

    assert "future_report_timestamp" not in {
        s.rule for s in at_boundary.signals
    }
    assert "future_report_timestamp" in {
        s.rule for s in beyond_boundary.signals
    }


def test_claim_frequency_threshold():
    below = screen_claim(
        [], [],
        customer_reference="CUSTOMER-1",
        prior_claim_count=2,
    )
    at_threshold = screen_claim(
        [], [],
        customer_reference="CUSTOMER-1",
        prior_claim_count=3,
    )

    assert "claim_frequency" not in {
        s.rule for s in below.signals
    }
    assert "claim_frequency" in {
        s.rule for s in at_threshold.signals
    }


def test_missing_customer_reference_does_not_trigger_frequency():
    result = screen_claim(
        [], [],
        customer_reference=None,
        prior_claim_count=10,
    )

    assert "claim_frequency" not in {
        s.rule for s in result.signals
    }


def test_naive_timestamps_are_treated_as_utc():
    incident = datetime(2026, 12, 10, 10)
    reported = datetime(2026, 12, 14, 10)

    result = screen_claim(
        [], [],
        incident_at=incident,
        reported_at=reported,
    )

    assert "excessive_reporting_delay" in {
        s.rule for s in result.signals
    }


def test_timezone_offsets_are_normalized():
    incident = datetime(2026, 12, 15, 10, tzinfo=UTC)
    reported = datetime(
        2026, 12, 15, 15,
        tzinfo=timezone(timedelta(hours=5)),
    )

    result = screen_claim(
        [], [],
        incident_at=incident,
        reported_at=reported,
    )

    assert "reported_before_incident" not in {
        s.rule for s in result.signals
    }


def test_timestamp_signal_works_without_images():
    result = screen_claim(
        [], [],
        incident_at=datetime(2026, 12, 15, 10, tzinfo=UTC),
        reported_at=datetime(2026, 12, 15, 9, tzinfo=UTC),
    )

    assert result.status == FraudStatus.REVIEW_REQUIRED


def test_multiple_fraud_rules_can_trigger_together():
    created = datetime(2026, 12, 15, 10, tzinfo=UTC)

    result = screen_claim(
        [], [],
        incident_at=created - timedelta(days=5),
        reported_at=created + timedelta(hours=1),
        created_at=created,
        customer_reference="CUSTOMER-3",
        prior_claim_count=4,
    )

    rules = {s.rule for s in result.signals}

    assert rules == {
        "excessive_reporting_delay",
        "future_report_timestamp",
        "claim_frequency",
    }


def test_custom_rule_configuration():
    config = FraudRuleConfig(
        frequency_window_days=7,
        frequency_prior_claim_threshold=2,
        max_reporting_delay_hours=24,
        future_report_tolerance_minutes=5,
    )

    result = screen_claim(
        [], [],
        incident_at=datetime(2026, 12, 15, 10, tzinfo=UTC),
        reported_at=datetime(2026, 12, 16, 11, tzinfo=UTC),
        customer_reference="CUSTOMER-4",
        prior_claim_count=2,
        config=config,
    )

    rules = {s.rule for s in result.signals}

    assert "claim_frequency" in rules
    assert "excessive_reporting_delay" in rules


def test_invalid_prior_claim_count_is_rejected():
    import pytest

    with pytest.raises(ValueError):
        screen_claim([], [], prior_claim_count=-1)

    with pytest.raises(ValueError):
        screen_claim([], [], prior_claim_count=True)
