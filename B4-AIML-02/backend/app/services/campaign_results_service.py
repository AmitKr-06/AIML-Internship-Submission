
from sqlalchemy import text

from src.database.connection import engine


def get_campaign_results(campaign_id: int | None = None) -> list[dict]:
    """
    Retrieve campaign performance summaries from PostgreSQL.

    If campaign_id is provided, retrieve only that campaign.
    Otherwise, retrieve all campaigns.
    """

    query = """
        SELECT
            c.campaign_id,
            c.campaign_name,
            c.strategy,
            c.budget_inr,
            c.status,
            c.is_synthetic,
            c.start_date,
            c.end_date,
            c.created_at,

            COUNT(ca.assignment_id) AS assigned_customers,

            COALESCE(SUM(ca.cost_inr), 0) AS total_cost_inr,

            AVG(ca.estimated_uplift) AS avg_estimated_uplift,

            AVG(ca.churn_probability) AS avg_churn_probability,

            COALESCE(SUM(ca.expected_value_inr), 0)
                AS total_expected_value_inr,

            COALESCE(SUM(ca.net_value_inr), 0)
                AS total_net_value_inr

        FROM churnshield.campaigns c

        LEFT JOIN churnshield.campaign_assignments ca
            ON c.campaign_id = ca.campaign_id
            AND c.is_synthetic = ca.is_synthetic

        WHERE (
            :campaign_id IS NULL
            OR c.campaign_id = :campaign_id
        )

        GROUP BY
            c.campaign_id,
            c.campaign_name,
            c.strategy,
            c.budget_inr,
            c.status,
            c.is_synthetic,
            c.start_date,
            c.end_date,
            c.created_at

        ORDER BY c.created_at DESC, c.campaign_id DESC
    """

    with engine.connect() as conn:
        rows = conn.execute(
            text(query),
            {"campaign_id": campaign_id}
        ).mappings().all()

    results = []

    for row in rows:
        results.append({
            "campaign_id": int(row["campaign_id"]),
            "campaign_name": row["campaign_name"],
            "strategy": row["strategy"],
            "budget_inr": float(row["budget_inr"]),
            "status": row["status"],
            "is_synthetic": row["is_synthetic"],

            "start_date": (
                row["start_date"].isoformat()
                if row["start_date"] else None
            ),

            "end_date": (
                row["end_date"].isoformat()
                if row["end_date"] else None
            ),

            "created_at": (
                row["created_at"].isoformat()
                if row["created_at"] else None
            ),

            "performance": {
                "assigned_customers": int(row["assigned_customers"]),
                "total_cost_inr": float(row["total_cost_inr"]),

                "avg_estimated_uplift": (
                    round(float(row["avg_estimated_uplift"]), 4)
                    if row["avg_estimated_uplift"] is not None
                    else None
                ),

                "avg_churn_probability": (
                    round(float(row["avg_churn_probability"]), 4)
                    if row["avg_churn_probability"] is not None
                    else None
                ),

                "total_expected_value_inr": float(
                    row["total_expected_value_inr"]
                ),

                "total_net_value_inr": float(
                    row["total_net_value_inr"]
                )
            }
        })

    return results
