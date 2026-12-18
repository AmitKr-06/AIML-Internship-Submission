from sqlalchemy import text

from src.database.connection import engine


def get_customers(
    limit: int = 20,
    offset: int = 0,
    search: str | None = None,
    churned: bool | None = None,
    contract: str | None = None,
    internet_service: str | None = None,
) -> dict:
    """
    Retrieve customers with search, filters and pagination.

    Includes the latest churn prediction and campaign summary.
    This function only reads data.
    """

    filters = """
        WHERE
            (:search IS NULL
                OR c.customer_id ILIKE '%' || :search || '%')

            AND (:churned IS NULL OR c.churned = :churned)

            AND (:contract IS NULL OR c.contract = :contract)

            AND (
                :internet_service IS NULL
                OR c.internet_service = :internet_service
            )
    """

    parameters = {
        "search": search.strip() if search and search.strip() else None,
        "churned": churned,
        "contract": contract,
        "internet_service": internet_service,
        "limit": limit,
        "offset": offset,
    }

    count_query = f"""
        SELECT COUNT(*)
        FROM churnshield.customers c
        {filters}
    """

    customer_query = f"""
        WITH latest_predictions AS (
            SELECT DISTINCT ON (customer_id)
                customer_id,
                model_name,
                model_version,
                score_type,
                churn_probability,
                threshold,
                predicted_churn,
                predicted_at
            FROM churnshield.churn_predictions
            ORDER BY customer_id, predicted_at DESC, prediction_id DESC
        ),

        campaign_summary AS (
            SELECT
                customer_id,
                COUNT(*) AS campaign_count,
                COALESCE(SUM(cost_inr), 0) AS total_campaign_cost_inr
            FROM churnshield.campaign_assignments
            GROUP BY customer_id
        )

        SELECT
            c.customer_id,
            c.data_source,
            c.data_split,
            c.senior_citizen,
            c.partner,
            c.dependents,
            c.tenure_months,
            c.internet_service,
            c.contract,
            c.payment_method,
            c.monthly_charges,
            c.total_charges,
            c.churned,
            c.tenure_group,
            c.total_service_count,

            lp.churn_probability,
            lp.threshold AS prediction_threshold,
            lp.predicted_churn,
            lp.model_name,
            lp.model_version,
            lp.predicted_at,

            COALESCE(cs.campaign_count, 0) AS campaign_count,

            COALESCE(
                cs.total_campaign_cost_inr, 0
            ) AS total_campaign_cost_inr

        FROM churnshield.customers c

        LEFT JOIN latest_predictions lp
            ON c.customer_id = lp.customer_id

        LEFT JOIN campaign_summary cs
            ON c.customer_id = cs.customer_id

        {filters}

        ORDER BY c.customer_id

        LIMIT :limit
        OFFSET :offset
    """

    with engine.connect() as connection:
        total = connection.execute(
            text(count_query),
            parameters,
        ).scalar_one()

        rows = connection.execute(
            text(customer_query),
            parameters,
        ).mappings().all()

    customers = []

    for row in rows:
        customers.append({
            "customer_id": row["customer_id"],
            "data_source": row["data_source"],
            "data_split": row["data_split"],
            "senior_citizen": row["senior_citizen"],
            "partner": row["partner"],
            "dependents": row["dependents"],
            "tenure_months": row["tenure_months"],
            "internet_service": row["internet_service"],
            "contract": row["contract"],
            "payment_method": row["payment_method"],
            "monthly_charges": float(row["monthly_charges"]),
            "total_charges": float(row["total_charges"]),
            "churned": row["churned"],
            "tenure_group": row["tenure_group"],
            "total_service_count": row["total_service_count"],

            "prediction": {
                "churn_probability": (
                    round(float(row["churn_probability"]), 4)
                    if row["churn_probability"] is not None
                    else None
                ),
                "threshold": (
                    float(row["prediction_threshold"])
                    if row["prediction_threshold"] is not None
                    else None
                ),
                "predicted_churn": row["predicted_churn"],
                "model_name": row["model_name"],
                "model_version": row["model_version"],
                "predicted_at": (
                    row["predicted_at"].isoformat()
                    if row["predicted_at"] else None
                ),
            },

            "campaign": {
                "campaign_count": int(row["campaign_count"]),
                "total_cost_inr": float(
                    row["total_campaign_cost_inr"]
                ),
            },
        })

    return {
        "total": int(total),
        "limit": limit,
        "offset": offset,
        "data": customers,
    }


def get_customer_by_id(customer_id: str) -> dict | None:
    """
    Retrieve a customer's complete profile,
    latest churn prediction and campaign history.
    """

    customer_query = text("""
        SELECT
            c.*,

            lp.churn_probability,
            lp.threshold AS prediction_threshold,
            lp.predicted_churn,
            lp.model_name,
            lp.model_version,
            lp.score_type,
            lp.predicted_at

        FROM churnshield.customers c

        LEFT JOIN LATERAL (
            SELECT
                cp.churn_probability,
                cp.threshold,
                cp.predicted_churn,
                cp.model_name,
                cp.model_version,
                cp.score_type,
                cp.predicted_at

            FROM churnshield.churn_predictions cp

            WHERE cp.customer_id = c.customer_id

            ORDER BY cp.predicted_at DESC, cp.prediction_id DESC

            LIMIT 1
        ) lp ON TRUE

        WHERE c.customer_id = :customer_id
    """)

    campaign_query = text("""
        SELECT
            ca.assignment_id,
            ca.campaign_id,
            ca.is_synthetic,
            ca.offer_id,
            ca.estimated_uplift,
            ca.churn_probability,
            ca.clv_inr,
            ca.cost_inr,
            ca.expected_value_inr,
            ca.net_value_inr,
            ca.created_at,

            c.campaign_name,
            c.strategy,
            c.status

        FROM churnshield.campaign_assignments ca

        LEFT JOIN churnshield.campaigns c
            ON ca.campaign_id = c.campaign_id
            AND ca.is_synthetic = c.is_synthetic

        WHERE ca.customer_id = :customer_id

        ORDER BY ca.created_at DESC, ca.assignment_id DESC
    """)

    parameters = {"customer_id": customer_id}

    with engine.connect() as connection:
        row = connection.execute(
            customer_query,
            parameters,
        ).mappings().first()

        if row is None:
            return None

        campaigns = connection.execute(
            campaign_query,
            parameters,
        ).mappings().all()

    customer = dict(row)

    for key in (
        "monthly_charges",
        "total_charges",
        "avg_monthly_spend",
        "charge_gap",
    ):
        if customer.get(key) is not None:
            customer[key] = float(customer[key])

    for key in ("created_at", "updated_at", "predicted_at"):
        if customer.get(key) is not None:
            customer[key] = customer[key].isoformat()

    customer["prediction"] = {
        "churn_probability": (
            round(float(customer["churn_probability"]), 4)
            if customer["churn_probability"] is not None
            else None
        ),
        "threshold": (
            float(customer["prediction_threshold"])
            if customer["prediction_threshold"] is not None
            else None
        ),
        "predicted_churn": customer["predicted_churn"],
        "model_name": customer["model_name"],
        "model_version": customer["model_version"],
        "score_type": customer["score_type"],
        "predicted_at": customer["predicted_at"],
    }

    for key in (
        "churn_probability",
        "prediction_threshold",
        "predicted_churn",
        "model_name",
        "model_version",
        "score_type",
        "predicted_at",
    ):
        customer.pop(key, None)

    customer["campaign_history"] = []

    for campaign in campaigns:
        item = dict(campaign)

        for key in (
            "estimated_uplift",
            "churn_probability",
            "clv_inr",
            "cost_inr",
            "expected_value_inr",
            "net_value_inr",
        ):
            if item.get(key) is not None:
                item[key] = float(item[key])

        if item.get("created_at") is not None:
            item["created_at"] = item["created_at"].isoformat()

        customer["campaign_history"].append(item)

    return customer
