
import math
import numbers

import numpy as np
import pandas as pd
from sqlalchemy import text

from src.constants import DATA_DIR
from src.database.connection import engine
from src.database.lookups import get_offer_lookup


# 1. LOAD OPTIMIZER OUTPUT AND DYNAMIC OFFER LOOKUP

OPTIMIZER_FILE = (
    DATA_DIR / "optimization_src" / "optimized_assignments.csv"
)

OFFERS = get_offer_lookup()

all_runs = pd.read_csv(OPTIMIZER_FILE)

required_columns = {
    "budget",
    "customerID",
    "offer",
    "uplift",
    "churn_score",
    "clv",
    "exp_value",
    "net_value",
    "cost",
}

missing_columns = required_columns - set(all_runs.columns)

if missing_columns:
    raise ValueError(
        f"Missing columns in optimizer CSV: {sorted(missing_columns)}"
    )


# 2. SELECT THE TWO CAMPAIGN GROUPS

discount_df = all_runs[
    (all_runs["budget"] == 50000)
    & (all_runs["offer"] == "d10")
].copy()

upgrade_df = all_runs[
    (all_runs["budget"] == 30000)
    & (all_runs["offer"] == "upg")
].copy()

if discount_df.empty or upgrade_df.empty:
    raise ValueError("Optimizer output has no rows for one of the campaigns.")

if len(discount_df) != 32:
    raise ValueError(f"Expected 32 d10 customers, found {len(discount_df)}.")

if len(upgrade_df) != 186:
    raise ValueError(f"Expected 186 upg customers, found {len(upgrade_df)}.")


# 3. READ DATABASE RECORDS

with engine.connect() as conn:

    campaigns = pd.read_sql(
        text("""
            SELECT
                campaign_id,
                budget_inr,
                is_synthetic
            FROM churnshield.campaigns
            WHERE campaign_id IN (1, 2)
        """),
        conn,
    )

    offers = pd.read_sql(text("""
            SELECT offer_id, offer_code, unit_cost_inr, is_active
            FROM churnshield.offers
            WHERE offer_code IN ('DISC_10', 'UPGRADE')
        """),
        conn,
    )

    existing_predictions = pd.read_sql(
        text("""
            SELECT customer_id, churn_probability
            FROM churnshield.churn_predictions
            WHERE model_version = 'xgb_tuned_v1'
        """),
        conn,
    )

    customer_ids = pd.read_sql(
        text("""
            SELECT customer_id
            FROM churnshield.customers
        """),
        conn,
    )["customer_id"]


# 4. VALIDATE EXISTING DATABASE RECORDS

if len(campaigns) != 2:
    raise ValueError("Campaign 1 and Campaign 2 were not both found.")

if campaigns["campaign_id"].duplicated().any():
    raise ValueError("Duplicate campaign IDs found.")

if not campaigns["is_synthetic"].all():
    raise ValueError("Both campaigns must be marked as synthetic.")

campaign_budget = dict(
    zip(campaigns["campaign_id"], campaigns["budget_inr"]))

expected_budgets = {
    1: 50000,
    2: 30000,
}

for campaign_id, expected_budget in expected_budgets.items():

    if campaign_id not in campaign_budget:
        raise ValueError(f"Campaign {campaign_id} was not found.")

    actual_budget = float(campaign_budget[campaign_id])

    if actual_budget != expected_budget:
        raise ValueError(f"Campaign {campaign_id} has budget "
            f"{actual_budget}, expected {expected_budget}."
        )


# Validate active offers and database IDs/costs.

if len(offers) != 2:
    raise ValueError("Required database offers were not both found.")

if offers["offer_code"].duplicated().any():
    raise ValueError("Duplicate offer codes found.")

if not offers["is_active"].all():
    raise ValueError("Required offers must be active.")

db_offer_map = offers.set_index("offer_code").to_dict("index")

expected_offer_codes = {
    "d10": "DISC_10",
    "upg": "UPGRADE",
}

for slug, code in expected_offer_codes.items():

    if code not in db_offer_map:
        raise ValueError(f"Offer {code} is missing from database.")

    db_offer = db_offer_map[code]
    lookup_offer = OFFERS[slug]

    if int(db_offer["offer_id"]) != lookup_offer["offer_id"]:
        raise ValueError(f"Offer ID mismatch for {slug}.")

    if not np.isclose(float(db_offer["unit_cost_inr"]), float(lookup_offer["unit_cost"]), atol=0.01 ):
        raise ValueError(f"Offer cost mismatch for {slug}.")


# 5. VALIDATE OPTIMIZER CUSTOMER SELECTIONS

if discount_df["customerID"].isna().any():
    raise ValueError("Missing customer IDs in d10 selection.")

if upgrade_df["customerID"].isna().any():
    raise ValueError("Missing customer IDs in upg selection.")

selected_ids = (
    set(discount_df["customerID"])
    | set(upgrade_df["customerID"])
)

if not selected_ids.issubset(set(customer_ids)):
    raise ValueError("Some optimizer customers are missing from customers table.")

if discount_df["customerID"].duplicated().any():
    raise ValueError("Duplicate customers in d10 selection.")

if upgrade_df["customerID"].duplicated().any():
    raise ValueError("Duplicate customers in upg selection.")

overlap = (
    set(discount_df["customerID"])
    & set(upgrade_df["customerID"])
)

if overlap:
    raise ValueError(f"{len(overlap)} customers appear in both campaigns.")


# 6. PREPARE CAMPAIGN ASSIGNMENTS
def prepare_assignments(df, campaign_id, slug):

    offer = OFFERS[slug]
    unit_cost = float(offer["unit_cost"])

    if not np.allclose(df["cost"].astype(float).values, unit_cost, atol=0.01):
        raise ValueError(f"Optimizer cost differs from database cost for {slug}.")

    result = pd.DataFrame({
        "campaign_id": campaign_id,
        "is_synthetic": True,
        "customer_id": df["customerID"].values,
        "offer_id": offer["offer_id"],
        "estimated_uplift": df["uplift"].values,
        "churn_probability": df["churn_score"].values,
        "clv_inr": df["clv"].values,
        "cost_inr": unit_cost,
        "expected_value_inr": df["exp_value"].values,
    })

    result["net_value_inr"] = (result["expected_value_inr"] - result["cost_inr"])

    gap = (result["net_value_inr"].values - df["net_value"].astype(float).values)

    if not np.allclose(gap, 0, atol=0.01):
        raise ValueError(f"Recalculated net value differs from optimizer for {slug}.")

    return result


discount_assignments = prepare_assignments(discount_df, 1, "d10")

upgrade_assignments = prepare_assignments(upgrade_df, 2, "upg")

assignments = pd.concat([discount_assignments, upgrade_assignments],ignore_index=True)


# 7. FINAL DATA VALIDATION
if len(assignments) != 218:
    raise ValueError(f"Expected 218 assignments, found {len(assignments)}.")

numeric_columns = [
    "estimated_uplift",
    "churn_probability",
    "clv_inr",
    "cost_inr",
    "expected_value_inr",
    "net_value_inr",
]

if not np.isfinite(
    assignments[numeric_columns].to_numpy(dtype=float)).all():
    raise ValueError("Non-finite numeric values found.")

if not assignments["churn_probability"].between(0, 1).all():
    raise ValueError("Invalid churn probabilities.")

if not assignments["estimated_uplift"].between(-1, 1).all():
    raise ValueError("Invalid estimated uplift.")

if assignments["clv_inr"].lt(0).any():
    raise ValueError("Invalid CLV values.")

if assignments["customer_id"].duplicated().any():
    raise ValueError("Duplicate customer assignments detected.")

campaign_costs = (assignments.groupby("campaign_id")["cost_inr"].sum())

for campaign_id, total_cost in campaign_costs.items():

    if total_cost > float(campaign_budget[campaign_id]):
        raise ValueError(f"Campaign {campaign_id} exceeds its budget.")


# 8. DIAGNOSE OPTIMIZER SCORES VS DATABASE PREDICTIONS

prediction_map = (existing_predictions.set_index("customer_id")["churn_probability"])

if prediction_map.index.duplicated().any():
    raise ValueError("Duplicate customer prediction records found for xgb_tuned_v1.")

test_rows = assignments[assignments["customer_id"].isin(prediction_map.index)].copy()

test_rows["db_churn_probability"] = (test_rows["customer_id"].map(prediction_map))

test_rows["score_difference"] = (test_rows["churn_probability"] - test_rows["db_churn_probability"])

print("\nCHURN SCORE DIAGNOSTICS")

print("Total assignments:", len(assignments))
print("Matching prediction records:", len(test_rows))
print("Matching customers:", test_rows["customer_id"].nunique())

if len(test_rows):

    print("Maximum absolute difference:", test_rows["score_difference"].abs().max())

    print("Mean absolute difference:", test_rows["score_difference"].abs().mean())

    print("Matching within tolerance:", (test_rows["score_difference"].abs() <= 1e-5).sum())

    print("Different beyond tolerance:", (test_rows["score_difference"].abs() > 1e-5).sum())

    print("\nFirst 10 mismatches:")

    print(test_rows.loc[test_rows["score_difference"].abs() > 1e-5,
            [
                "customer_id",
                "churn_probability",
                "db_churn_probability",
                "score_difference",
            ],
        ].head(10).to_string(index=False)
    )

else:
    print("No matching customers found.")


# 9. SAFE EXISTING-RECORD VERIFICATION

DB_COLUMNS = ["campaign_id", "is_synthetic","customer_id","offer_id",
    "estimated_uplift","churn_probability","clv_inr","cost_inr",
    "expected_value_inr","net_value_inr",
]

MONEY_COLUMNS = {"clv_inr","cost_inr","expected_value_inr","net_value_inr"}

INTEGER_COLUMNS = {"campaign_id","offer_id"}

BOOLEAN_COLUMNS = {"is_synthetic"}


def values_match(expected, actual, column):

    if pd.isna(expected):
        return actual is None

    if actual is None:
        return False

    if column in INTEGER_COLUMNS:
        return int(expected) == int(actual)

    if column in BOOLEAN_COLUMNS:
        return bool(expected) == bool(actual)

    if column in MONEY_COLUMNS:
        # NUMERIC database columns may round to two decimal places.
        return math.isclose(
            float(expected),
            float(actual),
            rel_tol=0,
            abs_tol=0.0051,
        )

    if isinstance(expected, numbers.Real):
        return math.isclose(
            float(expected),
            float(actual),
            rel_tol=0,
            abs_tol=1e-8,
        )

    return expected == actual


def verify_existing_assignments(conn):

    existing_rows = conn.execute(text("""
        SELECT campaign_id, is_synthetic,
            customer_id, offer_id,
            estimated_uplift, churn_probability, clv_inr,
            cost_inr, expected_value_inr, net_value_inr
        FROM churnshield.campaign_assignments
    """)).mappings().all()

    if len(existing_rows) != len(assignments):
        raise RuntimeError(f"Expected {len(assignments)} existing assignments, "
            f"found {len(existing_rows)}. "
            "No database records were changed."
        )

    expected_lookup = {(int(row["campaign_id"]), row["customer_id"]): row
        for row in assignments.to_dict("records")
    }

    actual_lookup = {(int(row["campaign_id"]), row["customer_id"]): row
        for row in existing_rows
    }

    if len(expected_lookup) != len(assignments):
        raise ValueError("Duplicate campaign/customer keys in prepared assignments.")

    if len(actual_lookup) != len(existing_rows):
        raise RuntimeError("Duplicate campaign/customer keys in the database.")

    if set(expected_lookup) != set(actual_lookup):
        raise RuntimeError("Existing campaign/customer combinations do not match " 
                           "the optimizer output. No database records were changed."
        )

    for key, expected_record in expected_lookup.items():

        actual_record = actual_lookup[key]

        for column in DB_COLUMNS:

            if not values_match(expected_record[column], actual_record[column], column):
                raise RuntimeError(f"Assignment mismatch for {key}, "
                    f"column '{column}': "
                    f"expected={expected_record[column]}, "
                    f"database={actual_record[column]}. "
                    "No database records were changed."
                )


# 10. INSERT OR VERIFY TRANSACTIONALLY

with engine.begin() as conn:

    # Prevent concurrent loaders from inserting duplicate assignments.
    conn.execute(text("""
        LOCK TABLE churnshield.campaign_assignments
        IN SHARE ROW EXCLUSIVE MODE
    """))

    current_count = conn.execute(text("""
        SELECT COUNT(*)
        FROM churnshield.campaign_assignments
    """)).scalar_one()

    if current_count == 0:

        assignments.to_sql(
            "campaign_assignments",
            con=conn,
            schema="churnshield",
            if_exists="append",
            index=False,
            chunksize=500,
            method="multi",
        )

        total = conn.execute(text("""
            SELECT COUNT(*)
            FROM churnshield.campaign_assignments
        """)).scalar_one()

        if total != len(assignments):
            raise RuntimeError(f"Expected {len(assignments)} inserted assignments, "
                f"found {total}."
            )

        status = "INSERTED SUCCESSFULLY"

    elif current_count == len(assignments):

        verify_existing_assignments(conn)

        total = current_count
        status = "ALREADY LOADED - EXISTING DATA VERIFIED"

    else:

        raise RuntimeError(f"campaign_assignments contains {current_count} records. "
            f"Expected either 0 or {len(assignments)}. "
            "No database records were modified."
        )


# 11. PRINT SUMMARY

print(f"\nCAMPAIGN ASSIGNMENTS: {status}")

print("Total assignments:", total)

print("\nCampaign summary:")

print(
    assignments.groupby("campaign_id").agg(
        customers=("customer_id", "count"),
        total_cost=("cost_inr", "sum"),
        avg_uplift=("estimated_uplift", "mean"),
        avg_churn_probability=("churn_probability", "mean"),
    ).to_string()
)

print("\nAll assignments marked is_synthetic = TRUE.")
