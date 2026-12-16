"""
Metadata-based fraud-risk inference.

Uses the frozen LightGBM pipeline from Notebook 12.
This module is separate from rule_engine.py, which detects reused images.

IMPORTANT:
- Fraud probability is an investigation-prioritisation signal only.
- The model was trained on historical 1994-1996 data.
- The 0.10 threshold is provisional.
- Automatic claim rejection is prohibited.
- Fault must be assessed and supplied before scoring.
"""
import json, math, joblib
from dataclasses import dataclass
from functools import lru_cache
from numbers import Real
from typing import Any, Mapping

import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import get_config
from src.exception import (ContractViolationError, InferenceError, ModelLoadError, ValidationError)
from src.logger import get_logger


logger = get_logger(__name__)

NOTE = (
    "Historical-model fraud-risk estimate for investigation prioritisation only. "
    "It is not proof of fraud and must not be used for automatic claim rejection. "
    "Human adjuster review is required."
)

@dataclass(frozen=True)
class FraudRiskResult:
    """Fraud-risk result for one claim."""

    fraud_probability: float
    priority_band: str
    investigation_required: bool
    decision_threshold: float
    threshold_status: str
    automatic_rejection: bool
    human_review_required: bool
    dataset_period: str
    note: str = NOTE


def _load_json(path):
    """Load a JSON artifact and ensure its root is an object."""
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelLoadError(f"Unable to read fraud metadata artifact: {path}") from exc

    if not isinstance(data, dict):
        raise ContractViolationError(f"Fraud metadata must contain a JSON object: {path}")

    return data

@lru_cache(maxsize=1)
def load_fraud_pipeline():
    """
    Load and validate the frozen fraud pipeline.

    get_config() verifies configured artifact SHA-256 hashes before
    this function loads the joblib artifact.
    """
    cfg = get_config().fraud_screening

    if cfg is None:
        raise ContractViolationError("Project contract has no fraud_screening configuration.")

    if cfg.automatic_rejection_allowed:
        raise ContractViolationError("Automatic fraud rejection must remain disabled.")

    if not cfg.fault_required or not cfg.human_review_required:
        raise ContractViolationError("Fraud scoring must require Fault and human review.")

    try:
        pipeline = joblib.load(cfg.pipeline_path)
    except Exception as exc:
        raise ModelLoadError("Unable to load the saved fraud screening pipeline.") from exc

    try:
        metadata = _load_json(cfg.metadata_path)
        schema = _load_json(cfg.feature_schema_path)

        expected_columns = schema["model_input_columns"]
        expected_encoded = schema["encoded_feature_names"]

        if not isinstance(expected_columns, list) or not expected_columns:
            raise ContractViolationError("Fraud model input schema is missing or invalid.")

        if any(not isinstance(column, str) or not column.strip()
               for column in expected_columns):
            raise ContractViolationError("Fraud model input schema contains invalid column names.")

        if len(expected_columns) != len(set(expected_columns)):
            raise ContractViolationError("Fraud model input schema contains duplicate columns.")

        # Validate the artifact type and structure before accessing
        # sklearn-specific attributes such as feature_names_in_.
        if not isinstance(pipeline, Pipeline):
            raise ContractViolationError(
                "Saved fraud artifact is not a compatible sklearn Pipeline."
            )

        if "pre" not in pipeline.named_steps or "model" not in pipeline.named_steps:
            raise ContractViolationError(
                "Fraud pipeline must contain 'pre' and 'model' steps."
            )

        actual_columns = getattr(pipeline, "feature_names_in_", None)

        if actual_columns is None:
            raise ContractViolationError(
                "Fraud pipeline is missing its fitted input feature names."
            )

        actual_columns = list(actual_columns)

        if actual_columns != expected_columns:
            raise ContractViolationError(
                "Fraud pipeline input feature order differs from the saved schema."
            )

        if (not isinstance(expected_encoded, list) or not expected_encoded
                or any(not isinstance(name, str) or not name.strip()
                       for name in expected_encoded)
                or len(expected_encoded) != len(set(expected_encoded))):
            raise ContractViolationError(
                "Fraud encoded feature schema is missing or invalid."
            )

        model = pipeline.named_steps["model"]

        if list(model.classes_) != [0, 1]:
            raise ContractViolationError(f"Unexpected fraud model classes: {list(model.classes_)}")

        actual_encoded = (pipeline.named_steps["pre"].get_feature_names_out().tolist())

        if actual_encoded != expected_encoded:
            raise ContractViolationError("Fraud preprocessor output differs from the saved feature schema.")

        metadata_columns = metadata["inputs"]["model_input_columns"]

        if metadata_columns != expected_columns:
            raise ContractViolationError("Fraud metadata and feature schema disagree on input order.")

        if metadata["operational_scope"]["automatic_rejection_allowed"] is not False:
            raise ContractViolationError("Fraud metadata permits an unsafe automatic rejection setting.")

        if metadata["operational_scope"]["human_review_required"] is not True:
            raise ContractViolationError("Fraud metadata must require human review.")

        if metadata["operational_scope"]["fault_required"] is not True:
            raise ContractViolationError("Fraud metadata must require Fault.")

        logger.info("Fraud pipeline loaded and validated: %s input features, %s encoded features",
            len(expected_columns), len(expected_encoded))

        return pipeline

    except (ContractViolationError, ModelLoadError):
        raise
    except Exception as exc:
        raise ModelLoadError("Fraud pipeline compatibility validation failed.") from exc

@lru_cache(maxsize=1)
def _load_fraud_metadata():
    """Load validated fraud metadata and feature schema."""
    cfg = get_config().fraud_screening

    if cfg is None:
        raise ContractViolationError("Project contract has no fraud_screening configuration.")

    metadata = _load_json(cfg.metadata_path)
    schema = _load_json(cfg.feature_schema_path)

    try:
        raw_fields = metadata["inputs"]["raw_fields"]
        allowed_values = metadata["inputs"]["allowed_values"]
        age_mapping = metadata["inputs"]["derived"]["vehicle_age_num"]["mapping"]
        spelling_fixes = metadata["inputs"]["cleaning"]["make_spelling_fixes"]
        columns = schema["model_input_columns"]
    except (KeyError, TypeError) as exc:
        raise ContractViolationError("Fraud metadata is missing required input definitions.") from exc

    if not isinstance(raw_fields, list) or not isinstance(allowed_values, dict):
        raise ContractViolationError("Invalid fraud input metadata.")

    if not isinstance(age_mapping, dict) or not isinstance(spelling_fixes, dict):
        raise ContractViolationError("Invalid fraud cleaning or age mapping metadata.")

    return {
        "raw_fields": raw_fields,
        "allowed_values": allowed_values,
        "age_mapping": age_mapping,
        "spelling_fixes": spelling_fixes,
        "columns": columns,
    }


def _required_text(record: Mapping[str, Any], field: str) -> str:
    """Read a required non-empty text field."""
    value = record.get(field)

    if value is None:
        raise ValidationError(f"Required fraud input '{field}' is missing.")

    if isinstance(value, bool):
        raise ValidationError(f"Fraud input '{field}' must not be a boolean.")

    text = str(value).strip()

    if not text:
        raise ValidationError(f"Required fraud input '{field}' is empty.")

    return text


def _validate_category(value: str, field: str, allowed_values: Mapping[str, Any]) -> str:
    """Validate a categorical value against saved training metadata."""
    allowed = allowed_values.get(field)

    if not isinstance(allowed, list) or not allowed:
        raise ContractViolationError(f"No valid category definition exists for '{field}'.")

    if value not in allowed:
        raise ValidationError(f"Invalid value for '{field}': {value!r}. " "Value is not present in the saved training categories.")

    return value


def _prepare_record(record: Mapping[str, Any]) -> pd.DataFrame:
    """
    Validate raw metadata and build the exact nine-column model input.

    The raw AgeOfVehicle category is mapped to vehicle_age_num.
    Deductible is converted to string to preserve training-time behaviour.
    """
    if not isinstance(record, Mapping):
        raise ValidationError("Fraud input must be a mapping of claim fields.")

    definitions = _load_fraud_metadata()

    for field in definitions["raw_fields"]:
        if field not in record:
            raise ValidationError(f"Required fraud input '{field}' is missing.")

    # Fault is a mandatory scoring-stage requirement.
    fault = _required_text(record, "Fault")
    fault = _validate_category(fault, "Fault", definitions["allowed_values"])

    cleaned = {}

    # Categorical fields are checked against the saved training vocabulary.
    for field in ("Month", "Make", "PolicyType", "AgeOfPolicyHolder", "AddressChange_Claim"):
        value = _required_text(record, field)

        if field == "Make":
            value = definitions["spelling_fixes"].get(value, value)

        cleaned[field] = _validate_category(value, field, definitions["allowed_values"])

    cleaned["Fault"] = fault

    # Deductible was treated as a categorical text field during training.
    deductible_value = record.get("Deductible")

    if deductible_value is None or isinstance(deductible_value, bool):
        raise ValidationError("Deductible must be a valid non-empty value.")

    if isinstance(deductible_value, Real):
        if not math.isfinite(float(deductible_value)):
            raise ValidationError("Deductible must be finite.")

        if not float(deductible_value).is_integer():
            raise ValidationError("Deductible must be a whole-number category.")

        deductible = str(int(deductible_value))
    else:
        deductible = str(deductible_value).strip()

    cleaned["Deductible"] = _validate_category(deductible, "Deductible", definitions["allowed_values"])

    # WeekOfMonth is numeric in the fitted preprocessing pipeline.
    week_value = record.get("WeekOfMonth")

    if isinstance(week_value, bool) or week_value is None:
        raise ValidationError("WeekOfMonth must be an integer from 1 to 5.")

    try:
        week_number = float(week_value)
    except (TypeError, ValueError) as exc:
        raise ValidationError("WeekOfMonth must be numeric.") from exc

    if (not math.isfinite(week_number) or not week_number.is_integer() or not 1 <= week_number <= 5):
        raise ValidationError("WeekOfMonth must be an integer from 1 to 5.")

    # Derive the numeric vehicle-age feature using the saved mapping.
    raw_vehicle_age = _required_text(record, "AgeOfVehicle")
    raw_vehicle_age = _validate_category(raw_vehicle_age, "AgeOfVehicle", definitions["allowed_values"])

    age_mapping = definitions["age_mapping"]

    if raw_vehicle_age not in age_mapping:
        raise ContractViolationError(f"No numeric vehicle-age mapping exists for {raw_vehicle_age!r}.")

    vehicle_age = age_mapping[raw_vehicle_age]

    if (isinstance(vehicle_age, bool) or not isinstance(vehicle_age, Real)
        or not math.isfinite(float(vehicle_age))):
        raise ContractViolationError("Saved vehicle-age mapping contains an invalid numeric value.")

    model_row = {
        "Month": cleaned["Month"],
        "WeekOfMonth": int(week_number),
        "Make": cleaned["Make"],
        "Fault": cleaned["Fault"],
        "PolicyType": cleaned["PolicyType"],
        "Deductible": cleaned["Deductible"],
        "AgeOfPolicyHolder": cleaned["AgeOfPolicyHolder"],
        "AddressChange_Claim": cleaned["AddressChange_Claim"],
        "vehicle_age_num": float(vehicle_age),
    }

    columns = definitions["columns"]

    if list(model_row.keys()) != columns:
        raise ContractViolationError("Prepared fraud input columns do not match the saved feature order.")

    return pd.DataFrame([model_row], columns=columns)

def predict_fraud_risk(record: Mapping[str, Any]) -> FraudRiskResult:
    """
    Predict fraud risk for one claim.

    HIGH means prioritise for investigation. It does not establish fraud
    and cannot trigger automatic approval or rejection.
    """
    cfg = get_config().fraud_screening

    if cfg is None:
        raise ContractViolationError("Project contract has no fraud_screening configuration.")

    if cfg.automatic_rejection_allowed:
        raise ContractViolationError("Automatic fraud rejection is prohibited by project policy.")

    if not cfg.human_review_required or not cfg.fault_required:
        raise ContractViolationError("Fraud scoring safety requirements are not satisfied.")

    try:
        model_input = _prepare_record(record)
        pipeline = load_fraud_pipeline()
        probabilities = pipeline.predict_proba(model_input)

        if probabilities.shape != (1, 2):
            raise InferenceError(f"Unexpected fraud probability output shape: {probabilities.shape}")
        probability = float(probabilities[0, 1])

        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise InferenceError("Fraud model returned an invalid probability.")

        if probability < cfg.low_band_below:
            band = "LOW"
        elif probability < cfg.decision_threshold:
            band = "MEDIUM"
        else:
            band = "HIGH"

        investigation_required = probability >= cfg.decision_threshold

        result = FraudRiskResult(
            fraud_probability=probability,
            priority_band=band,
            investigation_required=investigation_required,
            decision_threshold=cfg.decision_threshold,
            threshold_status=cfg.threshold_status,
            automatic_rejection=False,
            human_review_required=True,
            dataset_period=cfg.dataset_period,
        )

        logger.info("Fraud risk scored: probability=%.4f, band=%s, investigation_required=%s", probability, band, investigation_required)

        return result
    except ValidationError:
        raise
    except (ContractViolationError, ModelLoadError, InferenceError):
        raise
    except Exception as exc:
        logger.exception("Fraud inference failed.")
        raise InferenceError("Fraud-risk prediction failed.") from exc
