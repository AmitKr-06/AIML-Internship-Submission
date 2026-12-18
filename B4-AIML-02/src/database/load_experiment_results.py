
import math
import numbers

import pandas as pd
from sqlalchemy import text

from src.constants import REPORTS_DIR
from src.database.connection import engine


# SOURCE FILES

STATS_FILE = REPORTS_DIR / "statistical_test_results.csv"
SUMMARY_FILE = REPORTS_DIR / "ab_test_summary.csv"
LIFT_FILE = REPORTS_DIR / "retention_lift.csv"
HET_FILE = REPORTS_DIR / "heterogeneity_tests.csv"


# HELPERS

def clean(value):
    """Convert pandas NaN and numpy values into SQL-compatible values."""
    if pd.isna(value):
        return None

    return value.item() if hasattr(value, "item") else value


def get_offer_id(comparison, offer_ids):
    """
    Return the offer ID for the first offer mentioned in a comparison.

    For pairwise comparisons, this intentionally represents the
    first/primary offer in the comparison.
    """
    for offer, offer_id in offer_ids.items():
        if comparison.startswith(offer):
            return offer_id

    return None


def validate_columns(df, required_columns, filename):
    """Check that a CSV contains all required columns."""
    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"{filename} is missing required columns: {sorted(missing)}")


def validate_finite_values(records):
    """Reject infinite numeric values before inserting into PostgreSQL."""
    for record in records:
        for column, value in record.items():
            if value is None or isinstance(value, bool):
                continue

            if isinstance(value, numbers.Real):
                if not math.isfinite(float(value)):
                    raise ValueError(f"Non-finite value found in {column}: {value}")


def values_match(expected, actual, column):
    """Compare prepared values with values already stored in PostgreSQL."""

    if expected is None:
        return actual is None

    if actual is None:
        return False

    integer_columns = {
        "experiment_id",
        "offer_id",
        "n_treatment",
        "n_control",
    }

    boolean_columns = {"is_synthetic"}

    money_columns = {
        "est_incremental_revenue_inr",
        "est_incremental_margin_inr",
        "campaign_cost_inr",
        "est_incremental_profit_inr",
        "profit_ci_lower_inr",
        "profit_ci_upper_inr",
        "sim_expected_profit_inr",
        "sim_realized_profit_inr",
    }

    if column in integer_columns:
        return int(expected) == int(actual)

    if column in boolean_columns:
        return bool(expected) == bool(actual)

    if column in money_columns:
        # PostgreSQL NUMERIC(..., 2) rounds to two decimal places.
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


def verify_existing_records(conn, records, columns):
    """Verify existing records without inserting duplicates."""

    existing_rows = conn.execute(
        text(f""" SELECT {", ".join(columns)}
            FROM churnshield.experiment_results """)
    ).mappings().all()

    if len(existing_rows) != len(records):
        raise RuntimeError(f"Expected 35 existing results, found {len(existing_rows)}. "
            "No records inserted or modified."
        )

    expected_lookup = {(record["experiment_id"], record["comparison"]): record
        for record in records
    }

    actual_lookup = {(row["experiment_id"], row["comparison"]): row
        for row in existing_rows
    }

    if set(expected_lookup) != set(actual_lookup):
        raise RuntimeError("Existing experiment results do not match the expected "
            "experiment/comparison combinations. No changes made."
        )

    for key, expected_record in expected_lookup.items():
        actual_record = actual_lookup[key]

        for column in columns:
            if not values_match(
                expected_record[column],
                actual_record[column],
                column,
            ):
                raise RuntimeError(f"Existing result mismatch for {key}, "
                    f"column '{column}': "
                    f"expected={expected_record[column]}, "
                    f"database={actual_record[column]}. "
                    "No changes made."
                )


# LOAD REPORTS

stats = pd.read_csv(STATS_FILE)
summary = pd.read_csv(SUMMARY_FILE)
lift = pd.read_csv(LIFT_FILE)
heterogeneity = pd.read_csv(HET_FILE)

if len(stats) != 32:
    raise ValueError(f"Expected 32 statistical rows, got {len(stats)}")

if len(summary) != 20:
    raise ValueError(f"Expected 20 summary rows, got {len(summary)}")

if len(lift) != 23:
    raise ValueError(f"Expected 23 retention-lift rows, got {len(lift)}")

if len(heterogeneity) != 3:
    raise ValueError(f"Expected 3 heterogeneity rows, got {len(heterogeneity)}")


# VALIDATE SOURCE COLUMNS

validate_columns(
    stats,
    [
        "experiment", "comparison", "abs_lift",
        "ci_lo", "ci_hi", "z", "p_z",
        "p_chi2", "p_fisher", "p_holm", "p_bh",
    ],
    STATS_FILE.name,
)

validate_columns(
    summary,
    [
        "n_T", "n_C", "ret_T", "ret_C",
        "rel_lift_pct", "boot_lo", "boot_hi",
        "est_inc_retained", "est_inc_revenue",
        "est_inc_margin", "cost_rollout",
        "est_profit", "profit_lo", "profit_hi",
        "est_roi", "true_exp_profit", "real_profit",
        "strategy", "budget",
    ],
    SUMMARY_FILE.name,
)

validate_columns(
    lift,
    [
        "experiment", "comparison", "n_T", "n_C",
        "ret_T", "ret_C", "rel_lift_pct",
        "boot_lo", "boot_hi",
    ],
    LIFT_FILE.name,
)

validate_columns(heterogeneity, ["offer", "difference", "ci_lo", "ci_hi", "z", "p", "p_holm",],HET_FILE.name,)

# READ DATABASE DEFINITIONS

with engine.connect() as conn:

    experiments = conn.execute(text("""
        SELECT
            experiment_id,
            experiment_name,
            experiment_type,
            strategy,
            budget_inr
        FROM churnshield.experiments
        ORDER BY experiment_id
    """)).mappings().all()

    offer_rows = conn.execute(text("""
        SELECT offer_id, offer_code
        FROM churnshield.offers
    """)).mappings().all()


if len(experiments) != 21:
    raise ValueError(f"Expected 21 experiment definitions, found {len(experiments)}")


# DYNAMIC OFFER ID LOOKUP
offer_code_to_id = {
    row["offer_code"]: row["offer_id"]
    for row in offer_rows
}

required_offer_codes = {
    "DISC_10",
    "DISC_20",
    "UPGRADE",
}

missing_offer_codes = required_offer_codes - set(offer_code_to_id)

if missing_offer_codes:
    raise ValueError(f"Missing required offers in database: "
        f"{sorted(missing_offer_codes)}"
    )

OFFER_IDS = {
    "10% discount": offer_code_to_id["DISC_10"],
    "20% discount": offer_code_to_id["DISC_20"],
    "service upgrade": offer_code_to_id["UPGRADE"],
}


# MAP EXPERIMENT DEFINITIONS

pilot = [
    e for e in experiments
    if e["experiment_type"] == "pilot_multi_arm"
]

if len(pilot) != 1:
    raise ValueError("Could not identify exactly one pilot experiment.")

pilot_id = pilot[0]["experiment_id"]

strategy_ids = {}

for experiment in experiments:
    if experiment["experiment_type"] != "strategy_ab":
        continue

    key = (experiment["strategy"],int(experiment["budget_inr"]),)

    if key in strategy_ids:
        raise ValueError(f"Duplicate strategy experiment definition: {key}")

    strategy_ids[key] = experiment["experiment_id"]

if len(strategy_ids) != 20:
    raise ValueError(f"Expected 20 strategy experiments, found {len(strategy_ids)}")


# MAP STRATEGY SUMMARY ROWS

summary_lookup = {}

for row in summary.to_dict("records"):

    key = (row["strategy"], int(row["budget"]))

    if key in summary_lookup:
        raise ValueError(f"Duplicate summary record: {key}")

    summary_lookup[key] = row

if set(summary_lookup) != set(strategy_ids):
    raise ValueError("Strategy/budget combinations in the summary CSV "
        "do not match the database experiment definitions."
    )


# MAP PILOT RETENTION-LIFT ROWS

pilot_lift_rows = lift[lift["experiment"] == "pilot (all customers, randomized arms)"]

lift_lookup = {}

for row in pilot_lift_rows.to_dict("records"):

    comparison = row["comparison"]

    if comparison in lift_lookup:
        raise ValueError(f"Duplicate pilot retention-lift comparison: {comparison}")

    lift_lookup[comparison] = row

if len(lift_lookup) != 3:
    raise ValueError(f"Expected 3 overall pilot lift rows, found {len(lift_lookup)}")


# PREPARE STATISTICAL RESULTS

records = []

for row in stats.to_dict("records"):

    comparison = str(row["comparison"])
    experiment_label = str(row["experiment"])

    record = {
        "is_synthetic": True,
        "comparison": comparison,
        "offer_id": get_offer_id(comparison, OFFER_IDS),

        "n_treatment": None,
        "n_control": None,
        "retention_treatment": None,
        "retention_control": None,

        "absolute_lift": clean(row["abs_lift"]),
        "relative_lift_pct": None,

        "ci_lower": clean(row["ci_lo"]),
        "ci_upper": clean(row["ci_hi"]),
        "boot_ci_lower": None,
        "boot_ci_upper": None,

        "z_stat": clean(row["z"]),
        "p_value_z": clean(row["p_z"]),
        "p_value_chi2": clean(row["p_chi2"]),
        "p_value_fisher": clean(row["p_fisher"]),
        "p_value_holm": clean(row["p_holm"]),
        "p_value_bh": clean(row["p_bh"]),

        "est_incremental_retained": None,
        "est_incremental_revenue_inr": None,
        "est_incremental_margin_inr": None,
        "campaign_cost_inr": None,
        "est_incremental_profit_inr": None,
        "profit_ci_lower_inr": None,
        "profit_ci_upper_inr": None,
        "roi": None,
        "sim_expected_profit_inr": None,
        "sim_realized_profit_inr": None,
    }

    if experiment_label == "pilot":

        record["experiment_id"] = pilot_id

        # Detailed figures for the three overall pilot comparisons.
        if comparison in lift_lookup:

            lr = lift_lookup[comparison]

            record.update({
                "n_treatment": int(lr["n_T"]),
                "n_control": int(lr["n_C"]),
                "retention_treatment": clean(lr["ret_T"]),
                "retention_control": clean(lr["ret_C"]),
                "relative_lift_pct": clean(lr["rel_lift_pct"]),
                "boot_ci_lower": clean(lr["boot_lo"]),
                "boot_ci_upper": clean(lr["boot_hi"]),
            })

    elif experiment_label == "strategy A/B":

        matches = [
            key
            for key in strategy_ids
            if comparison == f"{key[0]} @ Rs {key[1]:,}"
        ]

        if len(matches) != 1:
            raise ValueError(f"Could not uniquely map strategy comparison: " f"{comparison}")

        key = matches[0]

        record["experiment_id"] = strategy_ids[key]

        if key not in summary_lookup:
            raise ValueError(f"Missing summary record for strategy: {key}")

        sr = summary_lookup[key]

        record.update({
            "n_treatment": int(sr["n_T"]),
            "n_control": int(sr["n_C"]),
            "retention_treatment": clean(sr["ret_T"]),
            "retention_control": clean(sr["ret_C"]),
            "relative_lift_pct": clean(sr["rel_lift_pct"]),
            "boot_ci_lower": clean(sr["boot_lo"]),
            "boot_ci_upper": clean(sr["boot_hi"]), "est_incremental_retained": clean(sr["est_inc_retained"]),
            "est_incremental_revenue_inr": clean(sr["est_inc_revenue"]),
            "est_incremental_margin_inr": clean(sr["est_inc_margin"]),
            "campaign_cost_inr": clean(sr["cost_rollout"]),
            "est_incremental_profit_inr": clean(sr["est_profit"]),
            "profit_ci_lower_inr": clean(sr["profit_lo"]),
            "profit_ci_upper_inr": clean(sr["profit_hi"]),
            "roi": clean(sr["est_roi"]),
            "sim_expected_profit_inr": clean(sr["true_exp_profit"]),
            "sim_realized_profit_inr": clean(sr["real_profit"]),
        })

    else:
        raise ValueError(f"Unknown statistical experiment label: " f"{experiment_label}")

    records.append(record)


if len(records) != 32:
    raise ValueError(f"Expected 32 statistical results, got {len(records)}")


# PREPARE HETEROGENEITY RESULTS

for row in heterogeneity.to_dict("records"):

    offer = str(row["offer"])

    if offer not in OFFER_IDS:
        raise ValueError(f"Unknown heterogeneity offer: {offer}")

    records.append({
        "experiment_id": pilot_id,
        "is_synthetic": True,

        "comparison": (
            f"Heterogeneity: {offer} | "
            "fiber, no tech support vs everyone else"
        ),

        "offer_id": OFFER_IDS[offer],

        "n_treatment": None,
        "n_control": None,
        "retention_treatment": None,
        "retention_control": None,

        "absolute_lift": clean(row["difference"]),
        "relative_lift_pct": None,

        "ci_lower": clean(row["ci_lo"]),
        "ci_upper": clean(row["ci_hi"]),
        "boot_ci_lower": None,
        "boot_ci_upper": None,

        "z_stat": clean(row["z"]),
        "p_value_z": clean(row["p"]),
        "p_value_chi2": None,
        "p_value_fisher": None,
        "p_value_holm": clean(row["p_holm"]),
        "p_value_bh": None,

        "est_incremental_retained": None,
        "est_incremental_revenue_inr": None,
        "est_incremental_margin_inr": None,
        "campaign_cost_inr": None,
        "est_incremental_profit_inr": None,
        "profit_ci_lower_inr": None,
        "profit_ci_upper_inr": None,
        "roi": None,
        "sim_expected_profit_inr": None,
        "sim_realized_profit_inr": None,
    })


# FINAL VALIDATION

if len(records) != 35:
    raise ValueError(f"Expected 35 total results, got {len(records)}")

prepared = pd.DataFrame(records)

if prepared.duplicated(["experiment_id", "comparison"]).any():
    raise ValueError("Duplicate experiment/comparison combination.")

# All records must belong to the synthetic dataset.
if not prepared["is_synthetic"].all():
    raise ValueError("Unexpected non-synthetic experiment result.")

# Validate p-values.
for column in ["p_value_z", "p_value_chi2","p_value_fisher","p_value_holm","p_value_bh"]:
    values = prepared[column].dropna()

    if not values.between(0, 1).all():
        raise ValueError(f"Invalid p-value in {column}")

# Validate retention rates.
for column in ["retention_treatment","retention_control"]:
    values = prepared[column].dropna()

    if not values.between(0, 1).all():
        raise ValueError(f"Invalid retention value in {column}")

# Validate sample sizes.
for column in ["n_treatment", "n_control"]:
    values = prepared[column].dropna()

    if (values < 0).any():
        raise ValueError(f"Negative sample size found in {column}")

# Validate confidence interval ordering.
for lower, upper in [("ci_lower", "ci_upper"), ("boot_ci_lower", "boot_ci_upper"), ("profit_ci_lower_inr", "profit_ci_upper_inr")]:
    valid = prepared[[lower, upper]].dropna()

    if (valid[lower] > valid[upper]).any():
        raise ValueError(f"Invalid confidence interval: {lower}, {upper}")

# Convert all pandas missing values to Python None.
records = [{
        key: clean(value) for key, value in record.items()
    }
    for record in records
]

validate_finite_values(records)


# DATABASE COLUMNS

columns = [
    "experiment_id",
    "is_synthetic",
    "comparison",
    "offer_id",
    "n_treatment",
    "n_control",
    "retention_treatment",
    "retention_control",
    "absolute_lift",
    "relative_lift_pct",
    "ci_lower",
    "ci_upper",
    "boot_ci_lower",
    "boot_ci_upper",
    "z_stat",
    "p_value_z",
    "p_value_chi2",
    "p_value_fisher",
    "p_value_holm",
    "p_value_bh",
    "est_incremental_retained",
    "est_incremental_revenue_inr",
    "est_incremental_margin_inr",
    "campaign_cost_inr",
    "est_incremental_profit_inr",
    "profit_ci_lower_inr",
    "profit_ci_upper_inr",
    "roi",
    "sim_expected_profit_inr",
    "sim_realized_profit_inr",
]

column_sql = ", ".join(columns)
value_sql = ", ".join(
    f":{column}" for column in columns)

insert_sql = text(f"""
    INSERT INTO churnshield.experiment_results({column_sql})
    VALUES({value_sql}) """)

# INSERT OR VERIFY TRANSACTIONALLY

with engine.begin() as conn:

    existing = conn.execute(text("""
        SELECT COUNT(*)
        FROM churnshield.experiment_results
    """)).scalar_one()

    if existing == 0:

        conn.execute(insert_sql, records)

        total = conn.execute(text("""
            SELECT COUNT(*)
            FROM churnshield.experiment_results
        """)).scalar_one()

        if total != 35:
            raise RuntimeError(f"Expected 35 inserted records, found {total}")

        status = "INSERTED SUCCESSFULLY"

    elif existing == 35:

        verify_existing_records(conn, records, columns)

        total = existing
        status = "ALREADY LOADED - EXISTING DATA VERIFIED"

    else:

        raise RuntimeError(f"experiment_results contains {existing} rows. "
            "Expected either 0 or 35. "
            "No records inserted or modified."
        )


# REPORT

print(f"\nEXPERIMENT RESULTS: {status}")
print("Statistical comparisons:", len(stats))
print("Heterogeneity comparisons:", len(heterogeneity))
print("Total results:", total)

with engine.connect() as conn:

    rows = conn.execute(text("""
        SELECT
            e.experiment_id,
            e.experiment_name,
            COUNT(r.result_id) AS result_count
        FROM churnshield.experiments e
        LEFT JOIN churnshield.experiment_results r
            ON r.experiment_id = e.experiment_id
        GROUP BY
            e.experiment_id,
            e.experiment_name
        ORDER BY
            e.experiment_id
    """)).fetchall()

    print("\nRESULTS BY EXPERIMENT:")

    for row in rows:
        print(row)
