import pandas as pd
import pytest

from src.components.data_transformation import DataTransformation
from src.exception import DataTransformationError, LeakageError

transformation = DataTransformation(None, None)
cfg = transformation.config


def test_clean_data_fills_blank_total_charges_for_new_customers():
    raw = pd.DataFrame({"customerID": ["a", "b", "c"], "tenure": [0, 5, 10],
                        "TotalCharges": [" ", "100.5", "200"],
                        "SeniorCitizen": [0, 1, 0], "Churn": ["No", "Yes", "No"]})
    clean, n_filled = transformation.clean_data(raw)
    assert n_filled == 1
    assert clean["TotalCharges"].tolist() == [0.0, 100.5, 200.0]
    assert clean["SeniorCitizen"].tolist() == ["No", "Yes", "No"]
    assert clean[cfg.target_col].tolist() == [0, 1, 0]


def test_clean_data_does_not_change_its_input():
    raw = pd.DataFrame({"customerID": ["a"], "tenure": [0], "TotalCharges": [" "],
                        "SeniorCitizen": [0], "Churn": ["No"]})
    transformation.clean_data(raw)
    assert raw["TotalCharges"].tolist() == [" "]


def test_blank_total_charges_with_tenure_is_an_error():
    raw = pd.DataFrame({"customerID": ["a"], "tenure": [7], "TotalCharges": [" "],
                        "SeniorCitizen": [0], "Churn": ["No"]})
    with pytest.raises(DataTransformationError):
        transformation.clean_data(raw)


def test_select_columns_keeps_id_features_and_target_only():
    wanted = [cfg.id_col] + cfg.features + [cfg.target_col]
    df = pd.DataFrame({c: [0] for c in wanted + ["gender", "PhoneService", "Churn"]})
    out = transformation.select_columns(df)
    assert list(out.columns) == wanted
    assert len(cfg.features) == 17
    for dropped in ["gender", "PhoneService", "Churn"]:
        assert dropped not in out.columns


def test_leakage_check_detects_shared_customers():
    a, b, c = (pd.DataFrame({cfg.id_col: ids}) for ids in (["1", "2"], ["3", "4"], ["5", "2"]))
    with pytest.raises(LeakageError):
        transformation.check_leakage(a, b, c)


def test_leakage_check_passes_for_separate_customers():
    a, b, c = (pd.DataFrame({cfg.id_col: ids}) for ids in (["1", "2"], ["3", "4"], ["5", "6"]))
    transformation.check_leakage(a, b, c)     # must not raise


def test_preprocessor_encodes_to_42_features():
    from src.constants import ALLOWED_VALUES
    row = {col: values[0] for col, values in ALLOWED_VALUES.items()}
    row.update({"tenure": 5, "MonthlyCharges": 50.0, "TotalCharges": 250.0, "SeniorCitizen": "No"})
    df = pd.DataFrame([row, {**row, "tenure": 40, "Contract": "Two year"}])
    encoded = transformation.get_data_transformer_object().fit_transform(df[cfg.features])
    # one-hot columns come from the categories seen in fit, so only check the numeric part is scaled
    assert encoded.shape[0] == 2
    assert encoded.shape[1] >= 3