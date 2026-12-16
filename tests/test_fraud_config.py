import copy
import json
from pathlib import Path

import pytest

from src.config import _parse_fraud_screening, load_config
from src.exception import ConfigError, ContractViolationError


@pytest.fixture
def fraud_contract():
    path = Path("configs/input_gate_contract.json")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def test_fraud_configuration_loads_and_preserves_safety_rules():
    fraud = load_config().fraud_screening

    assert fraud is not None
    assert fraud.pipeline_path.name == "fraud_pipeline.pkl"
    assert fraud.decision_threshold == 0.10
    assert fraud.low_band_below == 0.02
    assert fraud.threshold_status == "provisional"
    assert fraud.fault_required is True
    assert fraud.automatic_rejection_allowed is False
    assert fraud.human_review_required is True


def test_all_five_fraud_artifacts_exist(fraud_contract):
    fraud = _parse_fraud_screening(fraud_contract)

    paths = (
        fraud.model_path,
        fraud.preprocessor_path,
        fraud.pipeline_path,
        fraud.metadata_path,
        fraud.feature_schema_path,
    )

    assert all(path.is_file() for path in paths)


def test_automatic_fraud_rejection_is_prohibited(fraud_contract):
    contract = copy.deepcopy(fraud_contract)
    contract["fraud_screening"]["decision"][
        "automatic_rejection_allowed"
    ] = True

    with pytest.raises(ContractViolationError):
        _parse_fraud_screening(contract)


def test_fault_is_mandatory_before_fraud_scoring(fraud_contract):
    contract = copy.deepcopy(fraud_contract)
    contract["fraud_screening"]["decision"]["fault_required"] = False

    with pytest.raises(ContractViolationError):
        _parse_fraud_screening(contract)


def test_fraud_threshold_must_be_between_zero_and_one(fraud_contract):
    contract = copy.deepcopy(fraud_contract)
    contract["fraud_screening"]["decision"]["threshold"] = 1.5

    with pytest.raises(ConfigError):
        _parse_fraud_screening(contract)


def test_fraud_low_band_must_be_below_threshold(fraud_contract):
    contract = copy.deepcopy(fraud_contract)
    contract["fraud_screening"]["decision"]["low_band_below"] = 0.10

    with pytest.raises(ConfigError):
        _parse_fraud_screening(contract)


def test_fraud_threshold_must_remain_provisional(fraud_contract):
    contract = copy.deepcopy(fraud_contract)
    contract["fraud_screening"]["decision"][
        "threshold_status"
    ] = "production"

    with pytest.raises(ContractViolationError):
        _parse_fraud_screening(contract)


def test_human_review_cannot_be_disabled(fraud_contract):
    contract = copy.deepcopy(fraud_contract)
    contract["fraud_screening"]["decision"][
        "human_review_required"
    ] = False

    with pytest.raises(ContractViolationError):
        _parse_fraud_screening(contract)
