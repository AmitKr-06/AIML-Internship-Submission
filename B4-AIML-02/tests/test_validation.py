import numpy as np
import pandas as pd

from src.components.data_validation import DataValidation
from src.constants import ALLOWED_VALUES

validation = DataValidation(None)
cfg = validation.config


def good_row(customer_id: str) -> dict:
    row = {col: values[0] for col, values in ALLOWED_VALUES.items()}    # first allowed value of every categorical column
    row.update({"customerID": customer_id, "tenure": 5, "MonthlyCharges": 50.0, "TotalCharges": "250.0"})
    return row


def good_frame() -> pd.DataFrame:
    return pd.DataFrame([good_row("id1"), good_row("id2")])


def mentions(problems: list, text: str) -> bool:
    return any(text in p for p in problems)


def test_clean_frame_has_no_problems():
    assert validation.validate_split(good_frame()) == []


def test_missing_column_is_reported():
    problems = validation.validate_split(good_frame().drop(columns=["tenure"]))
    assert mentions(problems, "missing columns")


def test_unexpected_category_is_reported():
    df = good_frame()
    df.loc[0, "Contract"] = "Weekly"
    assert mentions(validation.validate_split(df), "Contract")


def test_missing_value_is_reported():
    df = good_frame()
    df.loc[0, "Partner"] = np.nan
    assert mentions(validation.validate_split(df), "Partner")


def test_duplicate_customer_is_reported():
    df = pd.DataFrame([good_row("id1"), good_row("id1")])
    assert mentions(validation.validate_split(df), "duplicate")


def test_out_of_range_charge_is_reported():
    df = good_frame()
    df.loc[0, "MonthlyCharges"] = 500.0
    assert mentions(validation.validate_split(df), "MonthlyCharges")


def test_blank_total_charges_is_only_allowed_for_new_customers():
    df = good_frame()
    df.loc[0, "TotalCharges"] = " "
    assert mentions(validation.check_total_charges(df), "tenure > 0")      # tenure is 5
    df.loc[0, "tenure"] = 0
    assert validation.check_total_charges(df) == []


def test_customers_shared_between_splits_are_reported():
    train = pd.DataFrame({cfg.id_col: ["1", "2"]})
    val = pd.DataFrame({cfg.id_col: ["3", "2"]})
    test = pd.DataFrame({cfg.id_col: ["4", "5"]})
    assert mentions(validation.check_no_leakage(train, val, test), "both train and validation")


def test_churn_rates_must_be_similar_across_splits():
    def frame(n_yes):
        return pd.DataFrame({cfg.target_raw: ["Yes"] * n_yes + ["No"] * (100 - n_yes)})
    assert validation.check_churn_rates(frame(27), frame(26), frame(27)) == []
    assert validation.check_churn_rates(frame(27), frame(10), frame(27)) != []