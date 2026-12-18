import json
from sqlalchemy import text
from src.database.connection import engine


def create_experiment(experiment_data: dict) -> dict:
    query = text("""
        INSERT INTO churnshield.experiments (
            experiment_name, experiment_type, campaign_id, 
            is_synthetic, strategy, budget_inr, treatment_share,
            randomization_seed, design_description, config
        )
        VALUES (
            :experiment_name, :experiment_type, :campaign_id,
            :is_synthetic, :strategy, :budget_inr, :treatment_share,
            :randomization_seed, :design_description,
            CAST(:config AS JSONB)
        )
        RETURNING
            experiment_id, experiment_name, experiment_type,
            campaign_id, is_synthetic, strategy, budget_inr,
            treatment_share, randomization_seed, design_description,
            config, created_at, updated_at
    """)

    parameters = {
        "experiment_name": experiment_data["experiment_name"],
        "experiment_type": experiment_data["experiment_type"],
        "campaign_id": experiment_data.get("campaign_id"),
        "is_synthetic": experiment_data.get("is_synthetic", True),
        "strategy": experiment_data.get("strategy"),
        "budget_inr": experiment_data.get("budget_inr"),
        "treatment_share": experiment_data.get("treatment_share"),
        "randomization_seed": experiment_data.get("randomization_seed", 42),
        "design_description": experiment_data.get("design_description"),
        "config": (
            json.dumps(experiment_data["config"])
            if experiment_data.get("config") is not None
            else None
        ),
    }

    with engine.begin() as connection:
        row = connection.execute(query, parameters).mappings().one()
    result = dict(row)

    # Convert database values into JSON-friendly values.
    if result["budget_inr"] is not None:
        result["budget_inr"] = float(result["budget_inr"])

    if result["created_at"] is not None:
        result["created_at"] = result["created_at"].isoformat()

    if result["updated_at"] is not None:
        result["updated_at"] = result["updated_at"].isoformat()

    return result


def get_experiments(limit: int = 50, offset: int = 0) -> list[dict]:
    query = text("""
        SELECT
            e.experiment_id,
            e.experiment_name,
            e.experiment_type,
            e.campaign_id,
            e.is_synthetic,
            e.strategy,
            e.budget_inr,
            e.treatment_share,
            e.randomization_seed,
            e.design_description,
            e.config,
            e.created_at,
            e.updated_at,
            (
                SELECT COUNT(*)
                FROM churnshield.experiment_participants ep
                WHERE ep.experiment_id = e.experiment_id
            ) AS participant_count,
            (
                SELECT COUNT(*)
                FROM churnshield.experiment_results er
                WHERE er.experiment_id = e.experiment_id
            ) AS result_count
        FROM churnshield.experiments e
        ORDER BY e.created_at DESC, e.experiment_id DESC
        LIMIT :limit OFFSET :offset
    """)

    with engine.connect() as connection:
        rows = connection.execute(
            query,
            {"limit": limit, "offset": offset},
        ).mappings().all()

    results = []

    for row in rows:
        item = dict(row)

        if item["budget_inr"] is not None:
            item["budget_inr"] = float(item["budget_inr"])

        if item["created_at"] is not None:
            item["created_at"] = item["created_at"].isoformat()

        if item["updated_at"] is not None:
            item["updated_at"] = item["updated_at"].isoformat()

        item["participant_count"] = int(item["participant_count"])
        item["result_count"] = int(item["result_count"])

        results.append(item)

    return results


def get_experiment_by_id(experiment_id: int) -> dict | None:
    query = text("""
        SELECT
            e.experiment_id, e.experiment_name, e.experiment_type, e.campaign_id,
            e.is_synthetic, e.strategy, e.budget_inr, e.treatment_share,
            e.randomization_seed, e.design_description, e.config, e.created_at, e.updated_at,
            (
                SELECT COUNT(*)
                FROM churnshield.experiment_participants ep
                WHERE ep.experiment_id = e.experiment_id
            ) AS participant_count,
            (
                SELECT COUNT(*)
                FROM churnshield.experiment_results er
                WHERE er.experiment_id = e.experiment_id
            ) AS result_count
        FROM churnshield.experiments e
        WHERE e.experiment_id = :experiment_id
    """)

    with engine.connect() as connection:
        row = connection.execute(query, {"experiment_id": experiment_id}).mappings().first()

    if row is None:
        return None
    result = dict(row)

    if result["budget_inr"] is not None:
        result["budget_inr"] = float(result["budget_inr"])

    if result["created_at"] is not None:
        result["created_at"] = result["created_at"].isoformat()

    if result["updated_at"] is not None:
        result["updated_at"] = result["updated_at"].isoformat()
    result["participant_count"] = int(result["participant_count"])
    result["result_count"] = int(result["result_count"])

    return result


def get_experiment_participants(experiment_id: int, limit: int = 100, offset: int = 0) -> dict | None:
    experiment_query = text("""
        SELECT experiment_id
        FROM churnshield.experiments
        WHERE experiment_id = :experiment_id
    """)

    participants_query = text("""
        SELECT
            participant_id, experiment_id, is_synthetic,
            customer_id, offer_id, arm, retained,
            churn_probability, clv_inr, cost_inr, created_at
        FROM churnshield.experiment_participants
        WHERE experiment_id = :experiment_id
        ORDER BY participant_id
        LIMIT :limit OFFSET :offset
    """)

    count_query = text("""
        SELECT COUNT(*)
        FROM churnshield.experiment_participants
        WHERE experiment_id = :experiment_id
    """)

    parameters = {"experiment_id": experiment_id, "limit": limit,"offset": offset}

    with engine.connect() as connection:
        experiment = connection.execute(
            experiment_query,
            {"experiment_id": experiment_id},
        ).first()

        if experiment is None:
            return None

        total = connection.execute(
            count_query,
            {"experiment_id": experiment_id},
        ).scalar_one()

        rows = connection.execute(participants_query,parameters).mappings().all()

    participants = []

    for row in rows:
        item = dict(row)

        for field in ("churn_probability", "clv_inr", "cost_inr"):
            if item[field] is not None:
                item[field] = float(item[field])

        if item["created_at"] is not None:
            item["created_at"] = item["created_at"].isoformat()

        participants.append(item)

    return {
        "experiment_id": experiment_id,
        "total_participants": int(total),
        "limit": limit,
        "offset": offset,
        "participants": participants,
    }


def get_experiment_results(experiment_id: int) -> dict | None:
    experiment_query = text("""
        SELECT experiment_id
        FROM churnshield.experiments
        WHERE experiment_id = :experiment_id
    """)

    results_query = text("""
        SELECT
            result_id, experiment_id, is_synthetic,
            comparison, offer_id, n_treatment, n_control,
            retention_treatment, retention_control, absolute_lift,
            relative_lift_pct, ci_lower, ci_upper, boot_ci_lower,
            boot_ci_upper, z_stat, p_value_z, p_value_chi2, p_value_fisher,
            p_value_holm, p_value_bh, est_incremental_retained, est_incremental_revenue_inr,
            est_incremental_margin_inr, campaign_cost_inr, est_incremental_profit_inr,
            profit_ci_lower_inr, profit_ci_upper_inr, roi, sim_expected_profit_inr,
            sim_realized_profit_inr, created_at
        FROM churnshield.experiment_results
        WHERE experiment_id = :experiment_id
        ORDER BY result_id
    """)

    with engine.connect() as connection:
        experiment = connection.execute(
            experiment_query,
            {"experiment_id": experiment_id},
        ).first()

        if experiment is None:
            return None

        rows = connection.execute(
            results_query,
            {"experiment_id": experiment_id},
        ).mappings().all()

    results = []

    float_fields = [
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
        "roi",
    ]

    money_fields = [
        "est_incremental_revenue_inr",
        "est_incremental_margin_inr",
        "campaign_cost_inr",
        "est_incremental_profit_inr",
        "profit_ci_lower_inr",
        "profit_ci_upper_inr",
        "sim_expected_profit_inr",
        "sim_realized_profit_inr",
    ]

    for row in rows:
        item = dict(row)

        for field in float_fields + money_fields:
            if item[field] is not None:
                item[field] = float(item[field])

        for field in ("n_treatment", "n_control", "offer_id"):
            if item[field] is not None:
                item[field] = int(item[field])

        if item["created_at"] is not None:
            item["created_at"] = item["created_at"].isoformat()

        results.append(item)

    return {
        "experiment_id": experiment_id,
        "total_results": len(results),
        "results": results,
        "simulation_metrics_note": (
            "sim_expected_profit_inr and sim_realized_profit_inr "
            "represent simulation truth, not observed real-world profit."
        ),
    }

