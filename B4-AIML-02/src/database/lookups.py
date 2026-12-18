
from decimal import Decimal

from sqlalchemy import text

from src.constants import OFFER_COST, OFFER_NAME
from src.database.connection import engine


# OFFER MAPPINGS

# Simulation slug -> database offer code
OFFER_CODES = {
    "d10": "DISC_10",
    "d20": "DISC_20",
    "upg": "UPGRADE",
}

# Display name -> simulation slug
# Example: "10% discount" -> "d10"
ARM_TO_SLUG = {name: slug for slug, name in OFFER_NAME.items() }

# CONFIGURATION VALIDATION

def validate_offer_configuration():
    """Ensure all configured offers have names and optimizer costs."""

    for slug in OFFER_CODES:

        if slug not in OFFER_COST:
            raise ValueError(f"Missing optimizer cost for offer slug: {slug}")

        if slug not in OFFER_NAME:
            raise ValueError(f"Missing display name for offer slug: {slug}")


# DATABASE OFFER LOOKUP

def get_offer_lookup() -> dict:
    """
    Fetch offer IDs and costs from PostgreSQL.

    Validates that database costs match optimizer configuration.

    Returns:
        {
            "d10": {
                "offer_id": 7,
                "unit_cost": 100.0,
                "offer_code": "DISC_10"
            },
            ...
        }
    """

    validate_offer_configuration()

    with engine.connect() as conn:

        rows = conn.execute(text("""
            SELECT
                offer_id,
                offer_code,
                unit_cost_inr
            FROM churnshield.offers
        """)).mappings().all()

    # Check for duplicate offer codes.
    by_code = {}

    for row in rows:

        code = row["offer_code"]

        if code in by_code:
            raise ValueError(f"Duplicate offer code found in database: {code}")

        by_code[code] = row

    # Build the lookup using database IDs.
    lookup = {}

    for slug, code in OFFER_CODES.items():

        if code not in by_code:
            raise ValueError(f"Offer {code} not found in churnshield.offers.")

        db_row = by_code[code]

        db_cost = Decimal(str(db_row["unit_cost_inr"]))
        configured_cost = Decimal(str(OFFER_COST[slug]))

        if db_cost != configured_cost:
            raise ValueError(f"{code}: offers table says Rs {db_cost:,.2f}, "
                f"but optimizer configuration says " f"Rs {configured_cost:,.2f}. "
                "Make them consistent before loading."
            )

        lookup[slug] = {
            "offer_id": int(db_row["offer_id"]),
            "unit_cost": float(db_cost),
            "offer_code": code,
        }

    return lookup
