import pytest

from src.config import get_config
from src.exception import ContractViolationError, ValidationError
from src.fraud.inference import (
    FraudRiskResult,
    _prepare_record,
    load_fraud_pipeline,
    predict_fraud_risk,
)


@pytest.fixture
def valid_fraud_record():
    return {
        "Month": "Jan",
        "WeekOfMonth": 3,
        "Make": "Honda",
        "Fault": "Policy Holder",
        "PolicyType": "Sedan - Collision",
        "Deductible": 300,
        "AgeOfPolicyHolder": "31 to 35",
        "AddressChange_Claim": "no change",
        "AgeOfVehicle": "new",
    }


def test_fraud_pipeline_loads_with_compatible_artifacts():
    pipeline = load_fraud_pipeline()

    assert pipeline is not None
    assert list(pipeline.named_steps) == ["pre", "model"]
    assert list(pipeline.feature_names_in_) == [
        "Month",
        "WeekOfMonth",
        "Make",
        "Fault",
        "PolicyType",
        "Deductible",
        "AgeOfPolicyHolder",
        "AddressChange_Claim",
        "vehicle_age_num",
    ]


def test_prepare_record_returns_exact_model_feature_order(valid_fraud_record):
    prepared = _prepare_record(valid_fraud_record)

    assert prepared.shape == (1, 9)
    assert list(prepared.columns) == [
        "Month",
        "WeekOfMonth",
        "Make",
        "Fault",
        "PolicyType",
        "Deductible",
        "AgeOfPolicyHolder",
        "AddressChange_Claim",
        "vehicle_age_num",
    ]


def test_prepare_record_maps_vehicle_age_to_numeric(valid_fraud_record):
    prepared = _prepare_record(valid_fraud_record)

    assert prepared.loc[0, "vehicle_age_num"] == 0.0
    assert "AgeOfVehicle" not in prepared.columns


def test_prepare_record_preserves_categorical_deductible(valid_fraud_record):
    prepared = _prepare_record(valid_fraud_record)

    assert prepared.loc[0, "Deductible"] == "300"


def test_prepare_record_applies_make_spelling_correction(valid_fraud_record):
    valid_fraud_record["Make"] = "Accura"

    prepared = _prepare_record(valid_fraud_record)

    assert prepared.loc[0, "Make"] == "Acura"


def test_missing_fault_is_rejected(valid_fraud_record):
    valid_fraud_record.pop("Fault")

    with pytest.raises(ValidationError):
        _prepare_record(valid_fraud_record)


def test_empty_fault_is_rejected(valid_fraud_record):
    valid_fraud_record["Fault"] = "   "

    with pytest.raises(ValidationError):
        _prepare_record(valid_fraud_record)


def test_invalid_fault_category_is_rejected(valid_fraud_record):
    valid_fraud_record["Fault"] = "Unknown Fault"

    with pytest.raises(ValidationError):
        _prepare_record(valid_fraud_record)


@pytest.mark.parametrize(
    "field,value",
    [
        ("Month", "Unknown Month"),
        ("Make", "Unknown Make"),
        ("PolicyType", "Unknown Policy"),
        ("AgeOfPolicyHolder", "Unknown Age"),
        ("AddressChange_Claim", "Unknown Address Change"),
        ("AgeOfVehicle", "unknown"),
    ],
)
def test_unknown_categories_are_rejected(valid_fraud_record, field, value):
    valid_fraud_record[field] = value

    with pytest.raises(ValidationError):
        _prepare_record(valid_fraud_record)


@pytest.mark.parametrize("week", [0, 6, 2.5, float("nan"), float("inf"), True])
def test_invalid_week_of_month_is_rejected(valid_fraud_record, week):
    valid_fraud_record["WeekOfMonth"] = week

    with pytest.raises(ValidationError):
        _prepare_record(valid_fraud_record)


@pytest.mark.parametrize("deductible", [None, True, 300.5, float("nan"), float("inf"), "999"])
def test_invalid_deductible_is_rejected(valid_fraud_record, deductible):
    valid_fraud_record["Deductible"] = deductible

    with pytest.raises(ValidationError):
        _prepare_record(valid_fraud_record)


def test_missing_required_raw_input_is_rejected(valid_fraud_record):
    valid_fraud_record.pop("AgeOfVehicle")

    with pytest.raises(ValidationError):
        _prepare_record(valid_fraud_record)


def test_real_fraud_prediction_returns_valid_result(valid_fraud_record):
    result = predict_fraud_risk(valid_fraud_record)
    cfg = get_config().fraud_screening

    assert isinstance(result, FraudRiskResult)
    assert 0.0 <= result.fraud_probability <= 1.0
    assert result.priority_band in {"LOW", "MEDIUM", "HIGH"}
    assert result.decision_threshold == cfg.decision_threshold
    assert result.threshold_status == cfg.threshold_status
    assert result.dataset_period == cfg.dataset_period


def test_prediction_band_matches_probability_threshold(valid_fraud_record):
    result = predict_fraud_risk(valid_fraud_record)
    cfg = get_config().fraud_screening

    if result.fraud_probability < cfg.low_band_below:
        expected_band = "LOW"
    elif result.fraud_probability < cfg.decision_threshold:
        expected_band = "MEDIUM"
    else:
        expected_band = "HIGH"

    assert result.priority_band == expected_band
    assert result.investigation_required == (
        result.fraud_probability >= cfg.decision_threshold
    )


def test_prediction_never_allows_automatic_rejection(valid_fraud_record):
    result = predict_fraud_risk(valid_fraud_record)

    assert result.automatic_rejection is False
    assert result.human_review_required is True
    assert "not proof of fraud" in result.note.lower()

def test_malformed_fraud_artifact_is_rejected_cleanly(monkeypatch):
    import src.fraud.inference as fraud_inference

    fraud_inference.load_fraud_pipeline.cache_clear()

    monkeypatch.setattr(
        fraud_inference.joblib,
        "load",
        lambda path: object(),
    )

    try:
        with pytest.raises(
            ContractViolationError,
            match="not a compatible sklearn Pipeline",
        ):
            fraud_inference.load_fraud_pipeline()
    finally:
        fraud_inference.load_fraud_pipeline.cache_clear()
