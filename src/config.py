import os, sys, platform
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, FrozenSet, Optional, Tuple

from src.constants import (ALL_OUTCOMES, CLASSIFIER_CLASS_MAP, COCO_VEHICLE_CLASS_IDS, ENV_CONTRACT_PATH,
    EXPECTED_DAMAGE_CLASSES, INPUT_GATE_CONTRACT_PATH, N_SEVERITY_FEATURES, SEVERITY_LABELS,
)
from src.exception import ( ArtifactNotFoundError, ConfigError, ContractViolationError)
from src.logger import get_logger
from src.utils import read_json_file, resolve_path, verify_checksum

logger = get_logger(__name__)

# Configuration dataclasses

@dataclass(frozen=True)
class VehicleGateConfig:
    weights_path: Path
    sha256: str
    confidence_threshold: float
    uncertain_below: float
    class_ids: Dict[str, int]

    def id_to_name(self) -> Dict[int, str]:
        return {class_id: class_name for class_name, class_id in self.class_ids.items()}


@dataclass(frozen=True)
class DamageClassifierConfig:
    weights_path: Path
    sha256: str
    class_map: Dict[int, str]
    uncertain_low: float
    uncertain_high: float

@dataclass(frozen=True)
class DamageYoloConfig:
    weights_path: Path
    sha256: str
    conf: float
    iou: float
    class_names: Dict[int, str]

@dataclass(frozen=True)
class PolicyConfig:
    allow_no_damage_autoclear: bool
    min_side: int
    min_gray_std: float
    absent_dc_prob: float
    absent_box_conf: float
    outcomes_without_review: FrozenSet[str]
    max_bytes: int = 25 * 1024 * 1024
    max_pixels: int = 60_000_000
    allowed_formats: Tuple[str, ...] = ("JPEG", "MPO", "PNG", "WEBP", "BMP")

@dataclass(frozen=True)
class SeverityAndCostConfig:
    risk_weights_path: Path
    risk_sha256: str
    severity_weights_path: Path
    severity_sha256: str
    class_order: Tuple[str, ...]
    features: Tuple[str, ...]
    low_below: float
    high_at_or_above: float
    yolo_conf: float
    cost_table_inr: Dict[str, float]
    severity_multipliers: Tuple[float, ...]
    cost_band: float
    currency: str
    cost_status: str
    output_status: str
    disclaimer: str
    risk_threshold: float = 0.15
    yolo_iou: float = 0.70
    yolo_imgsz: int = 640
    yolo_max_det: int = 300
    yolo_agnostic_nms: bool = False

@dataclass(frozen=True)
class FraudScreeningConfig:
    model_path: Path
    model_sha256: str
    preprocessor_path: Path
    preprocessor_sha256: str
    pipeline_path: Path
    pipeline_sha256: str
    metadata_path: Path
    metadata_sha256: str
    feature_schema_path: Path
    feature_schema_sha256: str
    decision_threshold: float
    low_band_below: float
    cost_ratio_r: float
    threshold_status: str
    fault_required: bool
    automatic_rejection_allowed: bool
    human_review_required: bool
    dataset_period: str


@dataclass(frozen=True)
class PipelineConfig:
    contract_path: Path
    created: Optional[str]
    vehicle_gate: VehicleGateConfig
    damage_classifier: DamageClassifierConfig
    damage_yolo: DamageYoloConfig
    policy: PolicyConfig
    severity_and_cost: Optional[SeverityAndCostConfig] = None
    fraud_screening: Optional[FraudScreeningConfig] = None
    environment: Dict[str, Any] = field(default_factory=dict)

# Validation helpers

def _require_mapping(value: Any, name: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"Configuration section '{name}' must be a JSON object.")
    return value

def _section(config: Dict[str, Any], name: str) -> Dict[str, Any]:
    if name not in config:
        raise ConfigError(f"Required configuration section is missing: '{name}'.")
    return _require_mapping(config[name], name)


def _get(config: Dict[str, Any], key: str, default: Any = None, required: bool = True) -> Any:
    if key in config:
        return config[key]
    if required:
        raise ConfigError(f"Required configuration value is missing: '{key}'.")
    return default

def _number(value: Any, name: str, minimum: Optional[float] = None, maximum: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"'{name}' must be a number.")

    result = float(value)

    if minimum is not None and result < minimum:
        raise ConfigError(f"'{name}' must be greater than or equal to {minimum}.")

    if maximum is not None and result > maximum:
        raise ConfigError(f"'{name}' must be less than or equal to {maximum}.")
    return result


def _integer(value: Any, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"'{name}' must be an integer.")

    if value < minimum:
        raise ConfigError(f"'{name}' must be greater than or equal to {minimum}.")
    return value


def _artifact(section: Dict[str, Any], section_name: str) -> Tuple[Path, str]:

    relative_path = _get(section, "weights")
    expected_hash = _get(section, "sha256")

    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ConfigError(f"Invalid artifact path in '{section_name}'.")

    if (not isinstance(expected_hash, str)
        or len(expected_hash) != 64 or any(c not in "0123456789abcdefABCDEF" for c in expected_hash)):
        raise ConfigError(f"Invalid SHA256 value in '{section_name}'.")

    artifact_path = resolve_path(relative_path)

    if not artifact_path.is_file():
        raise ArtifactNotFoundError(f"Model artifact not found: {artifact_path}")

    return artifact_path, expected_hash.lower()

def _integer_key_mapping(value: Any, name: str) -> Dict[int, str]:
    value = _require_mapping(value, name)
    result = {}

    for key, label in value.items():
        try:
            numeric_key = int(key)
        except (TypeError, ValueError) as error:
            raise ConfigError(f"Invalid class ID '{key}' in '{name}'.") from error

        if not isinstance(label, str) or not label.strip():
            raise ConfigError(f"Invalid class name for ID {numeric_key} in '{name}'.")
        result[numeric_key] = label

    if not result:
        raise ConfigError(f"'{name}' cannot be empty.")
    return result


def _parse_vehicle_gate(root: Dict[str, Any]) -> VehicleGateConfig:

    section = _section(root, "vehicle_gate")
    weights_path, sha256 = _artifact(section, "vehicle_gate")

    class_ids = _get(section, "coco_class_ids")
    class_ids = _require_mapping(class_ids, "vehicle_gate.coco_class_ids")

    class_ids = {
        str(name): _integer(class_id,
            f"vehicle_gate.coco_class_ids.{name}", minimum=0)
        for name, class_id in class_ids.items()
    }

    if class_ids != COCO_VEHICLE_CLASS_IDS:
        raise ContractViolationError("Vehicle gate COCO class IDs do not match src/constants.py.")

    confidence = _number(_get(section, "confidence_threshold"), "vehicle_gate.confidence_threshold", 0.0, 1.0)

    uncertain_below = _number(_get(section, "uncertain_below"), "vehicle_gate.uncertain_below", 0.0, 1.0)

    if uncertain_below < confidence:
        raise ConfigError("vehicle_gate.uncertain_below cannot be lower than " "confidence_threshold.")

    return VehicleGateConfig(
        weights_path=weights_path,sha256=sha256, confidence_threshold=confidence,
        uncertain_below=uncertain_below, class_ids=class_ids)


def _parse_damage_classifier(root: Dict[str, Any]) -> DamageClassifierConfig:
    section = _section(root, "damage_classifier")
    weights_path, sha256 = _artifact(section, "damage_classifier")

    class_map = _integer_key_mapping(_get(section, "class_map"), "damage_classifier.class_map")

    expected_map = CLASSIFIER_CLASS_MAP

    if class_map != expected_map:
        raise ContractViolationError("Damage classifier class map does not match " "src/constants.py.")
    band = _get(section, "uncertain_band")

    if not isinstance(band, (list, tuple)) or len(band) != 2:
        raise ConfigError("damage_classifier.uncertain_band must contain two values.")
    low = _number(band[0], "classifier uncertain lower bound", 0.0, 1.0)
    high = _number(band[1], "classifier uncertain upper bound", 0.0, 1.0)

    if low >= high:
        raise ConfigError("Classifier uncertainty lower bound must be below upper bound.")

    return DamageClassifierConfig(weights_path=weights_path, sha256=sha256, class_map=class_map,
        uncertain_low=low, uncertain_high=high)


def _parse_damage_yolo(root: Dict[str, Any]) -> DamageYoloConfig:
    section = _section(root, "damage_yolo")
    weights_path, sha256 = _artifact(section, "damage_yolo")

    class_names = _integer_key_mapping(_get(section, "class_names"), "damage_yolo.class_names")

    expected_names = {index: name for index, name in enumerate(EXPECTED_DAMAGE_CLASSES)}

    if class_names != expected_names:
        raise ContractViolationError("Damage YOLO class names or ordering do not match " "src/constants.py.")

    return DamageYoloConfig(weights_path=weights_path, sha256=sha256,
        conf=_number(_get(section, "conf"), "damage_yolo.conf", 0.0, 1.0),
        iou=_number(_get(section, "iou"), "damage_yolo.iou", 0.0, 1.0),
        class_names=class_names
    )


def _parse_policy(root: Dict[str, Any]) -> PolicyConfig:
    section = _section(root, "policy")
    allow_autoclear = _get(section, "ALLOW_NO_DAMAGE_AUTOCLEAR")

    if not isinstance(allow_autoclear, bool):
        raise ConfigError("ALLOW_NO_DAMAGE_AUTOCLEAR must be a boolean.")

    if allow_autoclear:
        raise ContractViolationError("Automatic no-damage clearance is prohibited.")

    outcomes = _get(section, "outcomes_without_review")
    if not isinstance(outcomes, list):
        raise ConfigError("policy.outcomes_without_review must be a list.")

    outcomes = frozenset(outcomes)
    unknown = outcomes - ALL_OUTCOMES

    if unknown:
        raise ContractViolationError(f"Unknown policy outcomes: {sorted(unknown)}")

    allowed_formats = _get(section, "ALLOWED_FORMATS", ["JPEG", "MPO", "PNG", "WEBP", "BMP"], required=False)

    if not isinstance(allowed_formats, list) or not allowed_formats:
        raise ConfigError("policy.ALLOWED_FORMATS must be a non-empty list.")

    return PolicyConfig(allow_no_damage_autoclear=False,
        min_side=_integer(
            _get(section, "MIN_SIDE"), "policy.MIN_SIDE"),
        min_gray_std=_number(
            _get(section, "MIN_GRAY_STD"),"policy.MIN_GRAY_STD", 0.0),
        absent_dc_prob=_number(
            _get(section, "ABSENT_DC_PROB"), "policy.ABSENT_DC_PROB", 0.0, 1.0),
        absent_box_conf=_number(
            _get(section, "ABSENT_BOX_CONF"), "policy.ABSENT_BOX_CONF", 0.0, 1.0),
        outcomes_without_review=outcomes,
        max_bytes=_integer(
            _get(section, "MAX_BYTES", 25 * 1024 * 1024, False), "policy.MAX_BYTES"),
        max_pixels=_integer(
            _get(section, "MAX_PIXELS", 60_000_000, False), "policy.MAX_PIXELS"),
        allowed_formats=tuple(
            str(item).upper() for item in allowed_formats),
    )


def _parse_severity_and_cost(root: Dict[str, Any]) -> SeverityAndCostConfig:
    section = _section(root, "severity_and_cost")
    risk = _section(section, "risk_model")
    severity = _section(section, "severity_model")
    triage = _section(section, "triage_cuts")
    yolo = _section(section, "yolo")
    cost = _section(section, "cost")

    risk_path, risk_hash = _artifact(risk, "severity_and_cost.risk_model")
    severity_path, severity_hash = _artifact(severity, "severity_and_cost.severity_model")
    risk_threshold = _number(_get(risk, "threshold"), "severity risk threshold", 0.0, 1.0)

    features = _get(section, "features")

    if not isinstance(features, list):
        raise ConfigError("severity_and_cost.features must be a list.")

    features = tuple(features)

    if len(features) != N_SEVERITY_FEATURES:
        raise ContractViolationError(f"Expected {N_SEVERITY_FEATURES} severity features; " f"received {len(features)}.")

    if len(set(features)) != len(features):
        raise ContractViolationError("Severity feature list contains duplicate names.")
    class_order = tuple(_get(severity, "class_order"))

    if class_order != tuple(SEVERITY_LABELS):
        raise ContractViolationError("Severity class order does not match src/constants.py.")

    low_below = _number(_get(triage, "low_below"),"severity triage low_below", 0.0, 1.0)

    high_at_or_above = _number(_get(triage, "high_at_or_above"), "severity triage high_at_or_above", 0.0, 1.0)

    if low_below >= high_at_or_above:
        raise ConfigError("Triage low_below must be lower than high_at_or_above.")

    cost_table = _require_mapping(_get(cost, "cost_table_inr"), "severity_and_cost.cost.cost_table_inr")

    cost_table = {
        str(name): _number(value, f"cost_table_inr.{name}", 0.0) for name, value in cost_table.items()}
    multipliers = _get(cost, "severity_multipliers")

    if not isinstance(multipliers, list) or len(multipliers) != 3:
        raise ConfigError("severity_multipliers must contain three values.")

    multipliers = tuple(_number(value, "severity multiplier", 0.0) for value in multipliers)

    if not isinstance(_get(cost, "currency"), str):
        raise ConfigError("Cost currency must be a string.")

    return SeverityAndCostConfig(
        risk_weights_path=risk_path, risk_sha256=risk_hash,
        severity_weights_path=severity_path,
        severity_sha256=severity_hash,class_order=class_order,
        features=features,low_below=low_below, high_at_or_above=high_at_or_above,
        yolo_conf=_number(_get(yolo, "conf"), "severity YOLO confidence", 0.0, 1.0),
        cost_table_inr=cost_table,severity_multipliers=multipliers,cost_band=_number(
            _get(cost, "cost_band"), "cost_band", 0.0),
        currency=_get(cost, "currency"), cost_status=_get(cost, "status"), output_status=_get(section, "output_status"),
        disclaimer=_get(section, "disclaimer"),risk_threshold=risk_threshold, yolo_iou=_number(
            _get(yolo, "iou"), "severity YOLO IoU", 0.0, 1.0),
        yolo_imgsz=_integer(
            _get(yolo, "imgsz"), "severity YOLO image size"),
        yolo_max_det=_integer(
            _get(yolo, "max_det"),"severity YOLO max detections"),
        yolo_agnostic_nms=bool(_get(yolo, "agnostic_nms"))
    )

def _parse_fraud_screening(root: Dict[str, Any]) -> FraudScreeningConfig:
    section = _section(root, "fraud_screening")

    model_path, model_hash = _artifact(
        _section(section, "model"), "fraud_screening.model"
    )
    preprocessor_path, preprocessor_hash = _artifact(
        _section(section, "preprocessor"), "fraud_screening.preprocessor"
    )
    pipeline_path, pipeline_hash = _artifact(
        _section(section, "pipeline"), "fraud_screening.pipeline"
    )
    metadata_path, metadata_hash = _artifact(
        _section(section, "metadata"), "fraud_screening.metadata"
    )
    feature_schema_path, feature_schema_hash = _artifact(
        _section(section, "feature_schema"), "fraud_screening.feature_schema"
    )

    decision = _section(section, "decision")

    threshold = _number(
        _get(decision, "threshold"),
        "fraud_screening.decision.threshold",
        0.0,
        1.0,
    )
    low_band = _number(
        _get(decision, "low_band_below"),
        "fraud_screening.decision.low_band_below",
        0.0,
        1.0,
    )

    if low_band >= threshold:
        raise ConfigError(
            "Fraud low_band_below must be lower than the decision threshold."
        )

    cost_ratio = _number(
        _get(decision, "cost_ratio_R"),
        "fraud_screening.decision.cost_ratio_R",
        0.000001,
    )

    threshold_status = _get(decision, "threshold_status")
    if threshold_status != "provisional":
        raise ContractViolationError(
            "Fraud threshold must remain explicitly marked provisional."
        )

    fault_required = _get(decision, "fault_required")
    automatic_rejection_allowed = _get(
        decision, "automatic_rejection_allowed"
    )
    human_review_required = _get(decision, "human_review_required")

    for name, value in (
        ("fault_required", fault_required),
        ("automatic_rejection_allowed", automatic_rejection_allowed),
        ("human_review_required", human_review_required),
    ):
        if not isinstance(value, bool):
            raise ConfigError(
                f"fraud_screening.decision.{name} must be a boolean."
            )

    if not fault_required:
        raise ContractViolationError(
            "Fraud scoring requires Fault to be assessed before inference."
        )

    if automatic_rejection_allowed:
        raise ContractViolationError(
            "Automatic fraud-based rejection is prohibited."
        )

    if not human_review_required:
        raise ContractViolationError(
            "Fraud screening must require human review."
        )

    dataset_period = _get(decision, "dataset_period")
    if not isinstance(dataset_period, str) or not dataset_period.strip():
        raise ConfigError(
            "fraud_screening.decision.dataset_period must be a non-empty string."
        )

    return FraudScreeningConfig(
        model_path=model_path,
        model_sha256=model_hash,
        preprocessor_path=preprocessor_path,
        preprocessor_sha256=preprocessor_hash,
        pipeline_path=pipeline_path,
        pipeline_sha256=pipeline_hash,
        metadata_path=metadata_path,
        metadata_sha256=metadata_hash,
        feature_schema_path=feature_schema_path,
        feature_schema_sha256=feature_schema_hash,
        decision_threshold=threshold,
        low_band_below=low_band,
        cost_ratio_r=cost_ratio,
        threshold_status=threshold_status,
        fault_required=fault_required,
        automatic_rejection_allowed=automatic_rejection_allowed,
        human_review_required=human_review_required,
        dataset_period=dataset_period,
    )


# Environment validation

def _check_environment(expected: Dict[str, Any]) -> Dict[str, Any]:

    if not isinstance(expected, dict):
        raise ConfigError("Contract environment must be a JSON object.")

    actual = {"python": platform.python_version(), "platform": platform.platform()}

    for package in ("torch", "torchvision", "ultralytics"):
        try:
            actual[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            actual[package] = None

    for name, expected_value in expected.items():
        if name in actual and actual[name] is not None:
            if str(expected_value) != str(actual[name]):
                logger.warning("Environment difference for %s: contract=%s, current=%s",
                    name, expected_value, actual[name])
    return actual

# Main configuration loader

def load_config(contract_path: Optional[str] = None, verify_hashes: bool = True) -> PipelineConfig:
    configured_path = (contract_path or os.getenv(ENV_CONTRACT_PATH) or str(INPUT_GATE_CONTRACT_PATH))
    path = resolve_path(configured_path)

    if not path.is_file():
        raise ArtifactNotFoundError(f"Input gate contract not found: {path}")
    try:
        root = read_json_file(path)
    except Exception as error:
        raise ConfigError(f"Unable to read configuration contract: {path}") from error

    root = _require_mapping(root, "root")

    vehicle_gate = _parse_vehicle_gate(root)
    damage_classifier = _parse_damage_classifier(root)
    damage_yolo = _parse_damage_yolo(root)
    policy = _parse_policy(root)
    severity_and_cost = _parse_severity_and_cost(root)
    fraud_screening = _parse_fraud_screening(root)

    if verify_hashes:
        artifacts = [
            ("vehicle_gate", vehicle_gate.weights_path, vehicle_gate.sha256),
            ("damage_classifier", damage_classifier.weights_path, damage_classifier.sha256),
            ("damage_yolo", damage_yolo.weights_path, damage_yolo.sha256),
            ("severity_risk", severity_and_cost.risk_weights_path, severity_and_cost.risk_sha256),
            ("severity_3class", severity_and_cost.severity_weights_path, severity_and_cost.severity_sha256),
            ("fraud_model", fraud_screening.model_path, fraud_screening.model_sha256),
            ("fraud_preprocessor", fraud_screening.preprocessor_path, fraud_screening.preprocessor_sha256),
            ("fraud_pipeline", fraud_screening.pipeline_path, fraud_screening.pipeline_sha256),
            ("fraud_metadata", fraud_screening.metadata_path, fraud_screening.metadata_sha256),
            ("fraud_feature_schema", fraud_screening.feature_schema_path, fraud_screening.feature_schema_sha256),
        ]

        for name, artifact_path, expected_hash in artifacts:
            if not verify_checksum(artifact_path, expected_hash):
                raise ContractViolationError(f"SHA256 verification failed for {name}: " f"{artifact_path}")

            logger.info("Artifact checksum verified: %s", name)

    environment = _check_environment(root.get("environment", {}))

    config = PipelineConfig(contract_path=path,created=root.get("created"),
        vehicle_gate=vehicle_gate, damage_classifier=damage_classifier, damage_yolo=damage_yolo,
        policy=policy,
        severity_and_cost=severity_and_cost,
        fraud_screening=fraud_screening,
        environment=environment,
    )

    logger.info("InsureClaim configuration loaded successfully: %s", path)

    return config

@lru_cache(maxsize=1)
def get_config() -> PipelineConfig:
    return load_config()
