
"""
Rule-based fraud screening signals.

These rules identify potential investigation signals. They do not prove fraud
and do not produce a fraud probability. Legitimate explanations may exist for
every signal; the adjuster makes the investigation decision.

Version 2:
- exact_duplicate_image: matching valid SHA-256 hashes across claims.
- near_duplicate_image: matching 64-bit pHashes within Hamming distance 5.
- claim_frequency: provisional count of previous claims for the same customer.
- reported_before_incident: reported timestamp precedes incident timestamp.
- excessive_reporting_delay: reporting delay exceeds a provisional limit.
- future_report_timestamp: reported timestamp is materially after server-side
  claim creation time.

Database queries remain in the API/CRUD layer.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import re
from typing import Dict, List, Optional, Sequence

from src.constants import FraudStatus


PHASH_MAX_DISTANCE = 5
SHA256_HEX_LENGTH = 64
PHASH_HEX_LENGTH = 16

_HEX_PATTERN = re.compile(r"^[0-9a-fA-F]+$")

NOTE = (
    "Investigation signals only. These rules are not a fraud probability "
    "and prove nothing; the adjuster decides whether to investigate. "
    "Frequency and timestamp thresholds are provisional heuristics."
)


@dataclass(frozen=True)
class FraudRuleConfig:
    """Configurable, provisional thresholds for rule-based screening."""

    frequency_window_days: int = 30
    frequency_prior_claim_threshold: int = 3
    max_reporting_delay_hours: int = 72
    future_report_tolerance_minutes: int = 15


@dataclass(frozen=True)
class StoredImage:
    claim_id: str
    image_id: str
    sha256: str
    phash: Optional[str]


@dataclass(frozen=True)
class FraudSignal:
    rule: str
    description: str
    evidence: Dict


@dataclass(frozen=True)
class FraudScreening:
    status: str
    signals: List[FraudSignal]
    note: str


def _is_valid_hex_hash(value: object, expected_length: int) -> bool:
    """Return whether a value is a correctly sized hexadecimal hash."""
    return (
        isinstance(value, str)
        and len(value) == expected_length
        and _HEX_PATTERN.fullmatch(value) is not None
    )


def _valid_sha256(value: object) -> bool:
    return _is_valid_hex_hash(value, SHA256_HEX_LENGTH)


def _valid_phash(value: object) -> bool:
    return _is_valid_hex_hash(value, PHASH_HEX_LENGTH)


def hamming_distance(a: str, b: str) -> int:
    """
    Count differing bits between two equal-length hexadecimal hashes.

    Raises:
        ValueError: If either hash is empty, malformed, or has a different
                    length from the other.
    """
    if not isinstance(a, str) or not isinstance(b, str):
        raise ValueError("Hashes must be strings.")

    if not a or not b:
        raise ValueError("Hashes must not be empty.")

    if len(a) != len(b):
        raise ValueError("Hashes must have equal lengths.")

    if not _HEX_PATTERN.fullmatch(a) or not _HEX_PATTERN.fullmatch(b):
        raise ValueError("Hashes must contain hexadecimal characters only.")

    return (int(a, 16) ^ int(b, 16)).bit_count()


def _validate_image_sequence(
    images: Sequence[StoredImage],
    name: str,
) -> None:
    if (
        isinstance(images, (str, bytes, bytearray))
        or not isinstance(images, Sequence)
    ):
        raise TypeError(f"{name} must be a sequence of StoredImage records.")

    for index, image in enumerate(images):
        if not isinstance(image, StoredImage):
            raise TypeError(
                f"{name}[{index}] must be a StoredImage instance."
            )


def _as_utc(value: Optional[datetime]) -> Optional[datetime]:
    """
    Normalize timestamps for comparison.

    SQLite may return naive datetimes for timezone-aware database columns.
    The application stores these values as UTC, so naive values are treated
    as UTC. Aware values are converted to UTC.
    """
    if value is None:
        return None

    if not isinstance(value, datetime):
        raise TypeError("Claim timestamps must be datetime instances or None.")

    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone.utc)

    return value.astimezone(timezone.utc)


def _timestamp_signal(
    rule: str,
    description: str,
    evidence: Dict,
) -> FraudSignal:
    return FraudSignal(rule, description, evidence)


def _screen_claim_events(
    *,
    incident_at: Optional[datetime],
    reported_at: Optional[datetime],
    created_at: Optional[datetime],
    customer_reference: Optional[str],
    prior_claim_count: int,
    config: FraudRuleConfig,
) -> List[FraudSignal]:
    """Evaluate timestamp and claim-frequency rules without database access."""

    signals: List[FraudSignal] = []

    incident = _as_utc(incident_at)
    reported = _as_utc(reported_at)
    created = _as_utc(created_at)

    if incident is not None and reported is not None:
        if reported < incident:
            signals.append(
                _timestamp_signal(
                    "reported_before_incident",
                    "The reported timestamp precedes the incident timestamp.",
                    {
                        "incident_at": incident.isoformat(),
                        "reported_at": reported.isoformat(),
                    },
                )
            )
        else:
            delay = reported - incident
            limit = timedelta(
                hours=config.max_reporting_delay_hours
            )

            if delay > limit:
                signals.append(
                    _timestamp_signal(
                        "excessive_reporting_delay",
                        "The time between the incident and its reported "
                        "timestamp exceeds the provisional reporting-delay "
                        "threshold.",
                        {
                            "reporting_delay_hours": round(
                                delay.total_seconds() / 3600, 2
                            ),
                            "threshold_hours":
                                config.max_reporting_delay_hours,
                        },
                    )
                )

    if reported is not None and created is not None:
        tolerance = timedelta(
            minutes=config.future_report_tolerance_minutes
        )

        if reported > created + tolerance:
            signals.append(
                _timestamp_signal(
                    "future_report_timestamp",
                    "The reported timestamp is materially later than "
                    "the server-side claim submission timestamp.",
                    {
                        "reported_at": reported.isoformat(),
                        "claim_created_at": created.isoformat(),
                        "tolerance_minutes":
                            config.future_report_tolerance_minutes,
                    },
                )
            )

    if customer_reference and customer_reference.strip():
        if prior_claim_count >= config.frequency_prior_claim_threshold:
            signals.append(
                FraudSignal(
                    "claim_frequency",
                    "Multiple previous claims exist for this customer "
                    "within the provisional rolling frequency window.",
                    {
                        "prior_claim_count": prior_claim_count,
                        "window_days": config.frequency_window_days,
                        "prior_claim_threshold":
                            config.frequency_prior_claim_threshold,
                    },
                )
            )

    return signals


def screen_claim(
    claim_images: Sequence[StoredImage],
    other_images: Sequence[StoredImage],
    *,
    incident_at: Optional[datetime] = None,
    reported_at: Optional[datetime] = None,
    created_at: Optional[datetime] = None,
    customer_reference: Optional[str] = None,
    prior_claim_count: int = 0,
    config: FraudRuleConfig = FraudRuleConfig(),
) -> FraudScreening:
    """
    Combine image, timestamp, and frequency investigation rules.

    The first two positional arguments remain compatible with version 1.

    prior_claim_count must be retrieved by the API/CRUD layer. It represents
    previous claims in the configured window, excluding the current claim.
    """

    _validate_image_sequence(claim_images, "claim_images")
    _validate_image_sequence(other_images, "other_images")

    if not isinstance(config, FraudRuleConfig):
        raise TypeError("config must be a FraudRuleConfig instance.")

    if (
        isinstance(prior_claim_count, bool)
        or not isinstance(prior_claim_count, int)
        or prior_claim_count < 0
    ):
        raise ValueError("prior_claim_count must be a non-negative integer.")

    if config.frequency_window_days <= 0:
        raise ValueError("frequency_window_days must be positive.")

    if config.frequency_prior_claim_threshold <= 0:
        raise ValueError("frequency_prior_claim_threshold must be positive.")

    if config.max_reporting_delay_hours < 0:
        raise ValueError("max_reporting_delay_hours must not be negative.")

    if config.future_report_tolerance_minutes < 0:
        raise ValueError(
            "future_report_tolerance_minutes must not be negative."
        )

    signals: List[FraudSignal] = []
    seen_signals = set()

    # Existing image rules: preserve their comparison and deduplication logic.
    for mine in claim_images:
        for other in other_images:

            if other.claim_id == mine.claim_id:
                continue

            if not mine.claim_id or not other.claim_id:
                continue

            evidence = {
                "image_id": mine.image_id,
                "other_claim_id": other.claim_id,
                "other_image_id": other.image_id,
            }

            if (
                _valid_sha256(mine.sha256)
                and _valid_sha256(other.sha256)
                and mine.sha256.lower() == other.sha256.lower()
            ):
                rule = "exact_duplicate_image"
                dedupe_key = (
                    rule,
                    mine.claim_id,
                    mine.image_id,
                    other.claim_id,
                    other.image_id,
                )

                if dedupe_key not in seen_signals:
                    signals.append(
                        FraudSignal(
                            rule,
                            "The identical image file is stored under "
                            "another claim.",
                            evidence,
                        )
                    )
                    seen_signals.add(dedupe_key)

                continue

            if _valid_phash(mine.phash) and _valid_phash(other.phash):
                distance = hamming_distance(mine.phash, other.phash)

                if distance <= PHASH_MAX_DISTANCE:
                    rule = "near_duplicate_image"
                    dedupe_key = (
                        rule,
                        mine.claim_id,
                        mine.image_id,
                        other.claim_id,
                        other.image_id,
                    )

                    if dedupe_key not in seen_signals:
                        signals.append(
                            FraudSignal(
                                rule,
                                "A visually similar image is stored under "
                                "another claim.",
                                {
                                    **evidence,
                                    "hamming_distance": distance,
                                },
                            )
                        )
                        seen_signals.add(dedupe_key)

    # Evaluate event metadata even when no images have been uploaded.
    signals.extend(
        _screen_claim_events(
            incident_at=incident_at,
            reported_at=reported_at,
            created_at=created_at,
            customer_reference=customer_reference,
            prior_claim_count=prior_claim_count,
            config=config,
        )
    )

    if signals:
        status = FraudStatus.REVIEW_REQUIRED
    elif not claim_images:
        status = FraudStatus.INSUFFICIENT_INFORMATION
    else:
        status = FraudStatus.NO_RULE_TRIGGERED

    return FraudScreening(status, signals, NOTE)
