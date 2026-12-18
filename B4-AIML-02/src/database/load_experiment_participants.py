
import numpy as np
import pandas as pd
from sqlalchemy import text

from src.constants import DATA_DIR
from src.database.connection import engine
from src.database.lookups import get_offer_lookup


# 1. PATHS AND DYNAMIC OFFER MAPPING

PILOT_FILE = (DATA_DIR / "campaign_simulation_src" / "synthetic_campaign_multi_arm.csv")

STRATEGY_FILE = (DATA_DIR / "experiments_src" / "campaign_experiment_results.csv")

# Offer IDs and costs are obtained dynamically from PostgreSQL.
OFFERS = get_offer_lookup()

OFFER_IDS = {slug: details["offer_id"] for slug, details in OFFERS.items()}

# Map the actual arm labels in the pilot CSV to optimizer offer slugs.
PILOT_ARM_TO_SLUG = {
    "10% discount": "d10",
    "20% discount": "d20",
    "service upgrade": "upg",
}


# 2. LOAD SOURCE DATA

if not PILOT_FILE.exists():
    raise FileNotFoundError(f"Pilot file not found: {PILOT_FILE}")

if not STRATEGY_FILE.exists():
    raise FileNotFoundError(f"Strategy file not found: {STRATEGY_FILE}")

pilot = pd.read_csv(PILOT_FILE)
strategy = pd.read_csv(STRATEGY_FILE)

required_pilot = {
    "customerID",
    "arm",
    "retained",
    "churn_score",
}

required_strategy = {
    "customerID",
    "offer",
    "cost",
    "clv",
    "churn_score",
    "strategy",
    "budget",
    "treated",
    "retained",
}

missing_pilot = required_pilot - set(pilot.columns)
missing_strategy = required_strategy - set(strategy.columns)

if missing_pilot:
    raise ValueError(f"Pilot CSV missing columns: {sorted(missing_pilot)}")

if missing_strategy:
    raise ValueError(
        f"Strategy CSV missing columns: {sorted(missing_strategy)}")

if len(pilot) != 7043:
    raise ValueError(f"Expected 7043 pilot rows, found {len(pilot)}.")

if len(strategy) != 3508:
    raise ValueError(f"Expected 3508 strategy rows, found {len(strategy)}.")


# 3. VALIDATE SOURCE DATA

if pilot["customerID"].isna().any():
    raise ValueError("Missing customer IDs in pilot data.")

if strategy["customerID"].isna().any():
    raise ValueError("Missing customer IDs in strategy data.")

if pilot["customerID"].duplicated().any():
    raise ValueError("Duplicate customer IDs in pilot data.")

if strategy.duplicated(["strategy", "budget", "customerID"]).any():
    raise ValueError("Duplicate customer within a strategy/budget.")

if not pilot["retained"].isin([0, 1, True, False]).all():
    raise ValueError("Invalid pilot retention values.")

if not strategy["retained"].isin([0, 1, True, False]).all():
    raise ValueError("Invalid strategy retention values.")

if not strategy["treated"].isin([0, 1, True, False]).all():
    raise ValueError("Invalid strategy treatment values.")

if not pilot["arm"].isin(["control", *PILOT_ARM_TO_SLUG.keys()]).all():
    unknown = pilot.loc[
        ~pilot["arm"].isin(
            ["control", *PILOT_ARM_TO_SLUG.keys()]
        ),
        "arm"
    ].unique()

    raise ValueError(f"Unknown pilot arms: {unknown}")

if not strategy["offer"].isin(OFFER_IDS).all():
    unknown = strategy.loc[
        ~strategy["offer"].isin(OFFER_IDS),
        "offer"
    ].unique()

    raise ValueError(f"Unknown strategy offers: {unknown}")


# Validate numeric source values.
for frame, columns, name in [(pilot, ["churn_score"], "pilot"),
    (strategy, ["cost", "clv", "churn_score", "budget"], "strategy"),]:
    for column in columns:
        frame[column] = pd.to_numeric(frame[column],errors="coerce")

        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Invalid numeric values in {name}.{column}.")

if not pilot["churn_score"].between(0, 1).all():
    raise ValueError("Invalid pilot churn scores.")

if not strategy["churn_score"].between(0, 1).all():
    raise ValueError("Invalid strategy churn scores.")

if strategy["cost"].lt(0).any():
    raise ValueError("Negative strategy costs.")

if strategy["clv"].lt(0).any():
    raise ValueError("Negative strategy CLV values.")

if strategy["budget"].le(0).any():
    raise ValueError("Invalid strategy budgets.")


# 4. VERIFY DATABASE OFFERS

with engine.connect() as conn:
    database_offers = pd.read_sql(
        text("""
            SELECT offer_id, offer_code, unit_cost_inr, is_active
            FROM churnshield.offers
            WHERE offer_code IN ('DISC_10', 'DISC_20', 'UPGRADE')
        """),
        conn
    )

if len(database_offers) != 3:
    raise ValueError("Expected DISC_10, DISC_20 and UPGRADE in offers table.")

if not database_offers["is_active"].all():
    raise ValueError("One or more required offers are inactive.")

DB_CODES = {
    "d10": "DISC_10",
    "d20": "DISC_20",
    "upg": "UPGRADE",
}

for slug, code in DB_CODES.items():

    db_row = database_offers.loc[database_offers["offer_code"] == code]

    if len(db_row) != 1:
        raise ValueError(f"Offer {code} is missing or duplicated.")

    db_offer = db_row.iloc[0]
    lookup_offer = OFFERS[slug]

    if int(db_offer["offer_id"]) != lookup_offer["offer_id"]:
        raise ValueError(f"Offer ID mismatch for {slug}.")

    if not np.isclose(float(db_offer["unit_cost_inr"]), float(lookup_offer["unit_cost"]), atol=0.01):
        raise ValueError(f"Offer cost mismatch for {slug}.")


# 5. READ EXPERIMENT DEFINITIONS

with engine.connect() as conn:
    experiment_rows = conn.execute(
        text("""
            SELECT
                experiment_id,
                experiment_name,
                experiment_type,
                strategy,
                budget_inr
            FROM churnshield.experiments
            ORDER BY experiment_id
        """)
    ).mappings().all()

if len(experiment_rows) != 21:
    raise ValueError(f"Expected 21 experiments, found {len(experiment_rows)}.")

pilot_experiments = [row for row in experiment_rows if row["experiment_type"] == "pilot_multi_arm"]

strategy_experiments = {(row["strategy"], int(row["budget_inr"])): row["experiment_id"]
    for row in experiment_rows
    if row["experiment_type"] == "strategy_ab"
}

if len(pilot_experiments) != 1:
    raise ValueError("Expected exactly one pilot_multi_arm experiment.")

if len(strategy_experiments) != 20:
    raise ValueError("Expected exactly 20 strategy_ab experiments.")

if len(strategy_experiments) != len([row for row in experiment_rows
    if row["experiment_type"] == "strategy_ab"]):
    raise ValueError("Duplicate strategy/budget experiment definitions.")

pilot_experiment_id = pilot_experiments[0]["experiment_id"]


# Verify that every strategy/budget combination in the CSV
# has a corresponding experiment definition.
source_experiment_keys = {(row.strategy, int(row.budget))
    for row in strategy.itertuples(index=False)
}

missing_experiments = (source_experiment_keys - set(strategy_experiments))

if missing_experiments:
    raise ValueError(f"Missing experiment definitions: {missing_experiments}")


# 6. PREPARE PILOT PARTICIPANTS

pilot_rows = []

for row in pilot.itertuples(index=False):

    arm = row.arm

    if arm == "control":
        offer_id = None
        cost = 0.0
        participant_arm = "control"

    else:
        slug = PILOT_ARM_TO_SLUG[arm]
        offer = OFFERS[slug]

        offer_id = offer["offer_id"]
        cost = float(offer["unit_cost"])
        participant_arm = "treatment"

    pilot_rows.append({
        "experiment_id": pilot_experiment_id,
        "is_synthetic": True,
        "customer_id": str(row.customerID),
        "offer_id": offer_id,
        "arm": participant_arm,
        "retained": bool(row.retained),
        "churn_probability": float(row.churn_score),
        "clv_inr": None,
        "cost_inr": cost,
    })


# 7. PREPARE STRATEGY A/B PARTICIPANTS

strategy_rows = []

for row in strategy.itertuples(index=False):

    key = (row.strategy, int(row.budget))

    if key not in strategy_experiments:
        raise ValueError(f"Experiment not found: {key}")

    slug = row.offer
    offer = OFFERS[slug]

    treated = bool(row.treated)

    # Validate the source offer cost against PostgreSQL.
    source_cost = float(row.cost)
    database_cost = float(offer["unit_cost"])

    if treated and not np.isclose(
        source_cost,
        database_cost,
        atol=0.01
    ):
        raise ValueError(f"Strategy cost mismatch for {slug}: "
            f"CSV={source_cost}, database={database_cost}."
        )

    strategy_rows.append({
        "experiment_id": strategy_experiments[key],
        "is_synthetic": True,
        "customer_id": str(row.customerID),
        # Keep planned offer in both arms because
        # randomization was within planned-offer strata.
        "offer_id": offer["offer_id"],
        "arm": "treatment" if treated else "control",
        "retained": bool(row.retained),
        "churn_probability": float(row.churn_score),
        "clv_inr": float(row.clv),
        "cost_inr": database_cost if treated else 0.0,
    })


# 8. VALIDATE PREPARED PARTICIPANTS

if len(pilot_rows) != 7043:
    raise ValueError("Incorrect pilot participant count.")

if len(strategy_rows) != 3508:
    raise ValueError("Incorrect strategy participant count.")

records = pilot_rows + strategy_rows

if len(records) != 10551:
    raise ValueError("Incorrect total participant count.")

prepared = pd.DataFrame(records)

if prepared["customer_id"].isna().any():
    raise ValueError("Missing prepared customer IDs.")

if prepared.duplicated(["experiment_id", "customer_id"]).any():
    raise ValueError("Duplicate customer within an experiment.")

if not prepared["churn_probability"].between(0, 1).all():
    raise ValueError("Invalid prepared churn probabilities.")

if not prepared["cost_inr"].ge(0).all():
    raise ValueError("Negative participant costs.")

if prepared["clv_inr"].dropna().lt(0).any():
    raise ValueError("Negative participant CLV values.")

if not prepared["is_synthetic"].all():
    raise ValueError("All experiment participants must be synthetic.")


# 9. VERIFY CUSTOMER IDs IN POSTGRESQL

with engine.connect() as conn:
    customer_ids = set(conn.execute(
            text("""
                SELECT customer_id
                FROM churnshield.customers
            """)
        ).scalars().all()
    )

missing_ids = set(prepared["customer_id"]) - customer_ids

if missing_ids:
    raise ValueError(f"{len(missing_ids)} participant customers " "are missing from the customers table.")


# 10. INSERT TRANSACTIONALLY

def same_optional_number(expected, actual, atol=1e-8):
    """Compare numeric values while correctly handling NULL values."""
    if expected is None or pd.isna(expected):
        return actual is None or pd.isna(actual)

    if actual is None or pd.isna(actual):
        return False

    return np.isclose(
        float(expected),
        float(actual),
        rtol=0,
        atol=atol
    )



def verify_existing_participants(conn, expected_records):
    """Verify that existing database records match the prepared source."""

    existing_rows = conn.execute(
        text("""
            SELECT
                experiment_id, is_synthetic, customer_id,offer_id, 
                arm, retained, churn_probability, clv_inr, cost_inr
            FROM churnshield.experiment_participants
        """)
    ).mappings().all()

    expected_by_key = {
        (int(row["experiment_id"]), str(row["customer_id"])): row
        for row in expected_records
    }

    actual_by_key = {
        (int(row["experiment_id"]), str(row["customer_id"])): row
        for row in existing_rows
    }

    if len(actual_by_key) != len(existing_rows):
        raise RuntimeError("Duplicate experiment/customer combinations found in database.")

    if set(expected_by_key) != set(actual_by_key):
        raise RuntimeError("Existing participant IDs do not match the source CSV data.")

    numeric_columns = ["churn_probability", "clv_inr", "cost_inr"]

    for key, expected in expected_by_key.items():
        actual = actual_by_key[key]

        for column in ["is_synthetic", "arm", "retained"]:
            if expected[column] != actual[column]:
                raise RuntimeError(f"Existing participant mismatch for {key}: {column}")

        expected_offer = expected["offer_id"]
        actual_offer = actual["offer_id"]

        if expected_offer is None:
            if actual_offer is not None:
                raise RuntimeError(f"Offer ID mismatch for participant {key}.")
        elif actual_offer is None or int(expected_offer) != int(actual_offer):
            raise RuntimeError(f"Offer ID mismatch for participant {key}.")

        for column in numeric_columns:
            tolerance = 0.0051 if column == "clv_inr" else 1e-8

            if not same_optional_number(expected[column], actual[column], atol=tolerance):
                raise RuntimeError(f"Existing participant mismatch for {key}: {column}. "
                    f"CSV={expected[column]}, DB={actual[column]}"
                )


participant_columns = [
    "experiment_id", "is_synthetic", "customer_id", "offer_id", 
    "arm", "retained", "churn_probability", "clv_inr", "cost_inr"]

insert_sql = text(f"""
    INSERT INTO churnshield.experiment_participants (
        {", ".join(participant_columns)}
    )
    VALUES (
        {", ".join(f":{column}" for column in participant_columns)}
    )
""")


# Insert only when the table is empty.
# If records already exist, verify them instead of inserting duplicates.

with engine.begin() as conn:

    existing = conn.execute(
        text("""
            SELECT COUNT(*)
            FROM churnshield.experiment_participants
        """)
    ).scalar_one()

    if existing == 0:
        conn.execute(insert_sql, records)
        total = conn.execute(
            text("""
                SELECT COUNT(*)
                FROM churnshield.experiment_participants
            """)
        ).scalar_one()

        if total != 10551:
            raise RuntimeError(f"Expected 10551 records after insertion, found {total}.")
        status = "INSERTED SUCCESSFULLY"
    elif existing == 10551:
        verify_existing_participants(conn, records)
        total = existing
        status = "ALREADY LOADED - EXISTING DATA VERIFIED"
    else:
        raise RuntimeError(f"Participant table contains {existing} rows. "
            "Expected either 0 or 10551. "
            "No records inserted or modified."
        )


# 11. PRINT RESULTS

print("\nEXPERIMENT PARTICIPANTS:", status)

print("Pilot participants:", len(pilot_rows))
print("Strategy participants:", len(strategy_rows))
print("Total participants:", total)

print("\nPARTICIPANTS BY EXPERIMENT:")

with engine.connect() as conn:

    summary = conn.execute(
        text("""
            SELECT
                e.experiment_id,
                e.experiment_name,
                COUNT(p.participant_id) AS participants
            FROM churnshield.experiments e
            LEFT JOIN churnshield.experiment_participants p
                ON p.experiment_id = e.experiment_id
            GROUP BY
                e.experiment_id,
                e.experiment_name
            ORDER BY e.experiment_id
        """)
    ).fetchall()

    for row in summary:
        print(row)