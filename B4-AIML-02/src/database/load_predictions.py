
import pandas as pd
from sqlalchemy import text

from src.database.connection import engine
from src.constants import PREDICTIONS_SRC_DIR, PREDICTIONS_FILE

# Load generated predictions
file_path = PREDICTIONS_SRC_DIR / PREDICTIONS_FILE
df = pd.read_csv(file_path)

expected_version = "xgb_tuned_v1"

# Validate prediction file
required_columns = [
    "customer_id",
    "model_name",
    "model_version",
    "score_type",
    "churn_probability",
    "threshold",
    "predicted_churn",
]

assert all(col in df.columns for col in required_columns)
assert len(df) == 1057
assert df["customer_id"].is_unique
assert df["churn_probability"].between(0, 1).all()
assert (df["model_version"] == expected_version).all()
assert (df["score_type"] == "holdout").all()

# Verify customers and insert within one transaction
with engine.begin() as conn:

    result = conn.execute(text("""
        SELECT customer_id
        FROM churnshield.customers
        WHERE data_split = 'test'
          AND data_source = 'ibm_telco_sample'
    """))

    database_ids = {row[0] for row in result.fetchall()}
    prediction_ids = set(df["customer_id"])

    if database_ids != prediction_ids:
        raise ValueError("Prediction customer IDs do not match test customers.")

    existing = conn.execute(text("""
        SELECT COUNT(*)
        FROM churnshield.churn_predictions
        WHERE model_version = :version
    """), {"version": expected_version}).scalar()

    if existing:
        raise ValueError(
            f"{existing} predictions already exist for this model version. "
            "Insertion stopped to prevent duplicates."
        )

    df.to_sql(
        name="churn_predictions",
        con=conn,
        schema="churnshield",
        if_exists="append",
        index=False,
        chunksize=500,
        method="multi",
    )

    total = conn.execute(text("""
        SELECT COUNT(*)
        FROM churnshield.churn_predictions
        WHERE model_version = :version
          AND score_type = 'holdout'
    """), {"version": expected_version}).scalar()

    assert total == 1057, f"Expected 1057 records, found {total}"

print("PREDICTIONS INSERTED SUCCESSFULLY")
print("Inserted records:", total)
print("Model version:", expected_version)
