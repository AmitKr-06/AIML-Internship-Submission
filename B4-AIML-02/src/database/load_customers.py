
import pandas as pd
from sqlalchemy import text

from connection import engine, PROJECT_ROOT

# Dataset paths
DATASETS = {
    "train": PROJECT_ROOT / "data" / "processed" / "train.csv",
    "validation": PROJECT_ROOT / "data" / "processed" / "validation.csv",
    "test": PROJECT_ROOT / "data" / "processed" / "test.csv",
}

# CSV column names -> PostgreSQL column names
COLUMN_MAPPING = {
    "customerID": "customer_id",
    "SeniorCitizen": "senior_citizen",
    "Partner": "partner",
    "Dependents": "dependents",
    "tenure": "tenure_months",
    "MultipleLines": "multiple_lines",
    "InternetService": "internet_service",
    "OnlineSecurity": "online_security",
    "OnlineBackup": "online_backup",
    "DeviceProtection": "device_protection",
    "TechSupport": "tech_support",
    "StreamingTV": "streaming_tv",
    "StreamingMovies": "streaming_movies",
    "Contract": "contract",
    "PaperlessBilling": "paperless_billing",
    "PaymentMethod": "payment_method",
    "MonthlyCharges": "monthly_charges",
    "TotalCharges": "total_charges",
    "avg_monthly_spend": "avg_monthly_spend",
    "charge_gap": "charge_gap",
    "tenure_group": "tenure_group",
    "total_service_count": "total_service_count",
    "churn": "churned",
}

def load_customers():
    frames = []

    for split_name, file_path in DATASETS.items():
        if not file_path.exists():
            raise FileNotFoundError(f"Dataset not found: {file_path}")

        df = pd.read_csv(file_path)

        df = df.rename(columns=COLUMN_MAPPING)
        df["data_split"] = split_name
        df["data_source"] = "ibm_telco_sample"

        # Convert churn: 0/1 -> False/True
        df["churned"] = df["churned"].astype(bool)

        frames.append(df)

        print(f"{split_name}: {len(df)} records prepared")

    customers = pd.concat(frames, ignore_index=True)

    # Confirm no duplicate customer IDs
    if customers["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer IDs detected!")

    # Confirm total expected records
    if len(customers) != 7043:
        raise ValueError(f"Expected 7043 records, found {len(customers)}")

    # Confirm database is empty before inserting
    with engine.connect() as connection:
        existing_count = connection.execute(
            text("SELECT COUNT(*) FROM customers")
        ).scalar()

    if existing_count != 0:
        raise RuntimeError(
            f"Customers table already contains {existing_count} records. "
            "Loading stopped to prevent duplicates."
        )

    # Insert all records in one transaction
    customers.to_sql(
        name="customers",
        con=engine,
        schema="churnshield",
        if_exists="append",
        index=False,
        chunksize=1000,
        method="multi",
    )

    print("\nCustomer loading completed successfully!")
    print("Total inserted:", len(customers))


if __name__ == "__main__":
    load_customers()
