SET search_path TO churnshield;

CREATE TABLE experiment_results (
    result_id                    BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    experiment_id                BIGINT NOT NULL,
    is_synthetic                 BOOLEAN NOT NULL DEFAULT TRUE,
    comparison                   TEXT NOT NULL,   -- e.g. 'service upgrade vs control'
    offer_id                     SMALLINT REFERENCES offers (offer_id),
    n_treatment                  INTEGER CHECK (n_treatment >= 0),
    n_control                    INTEGER CHECK (n_control >= 0),
    retention_treatment          DOUBLE PRECISION CHECK (retention_treatment BETWEEN 0 AND 1),
    retention_control            DOUBLE PRECISION CHECK (retention_control BETWEEN 0 AND 1),
    absolute_lift                DOUBLE PRECISION,
    relative_lift_pct            DOUBLE PRECISION,
    ci_lower                     DOUBLE PRECISION,
    ci_upper                     DOUBLE PRECISION,
    boot_ci_lower                DOUBLE PRECISION,
    boot_ci_upper                DOUBLE PRECISION,
    z_stat                       DOUBLE PRECISION,
    p_value_z                    DOUBLE PRECISION CHECK (p_value_z BETWEEN 0 AND 1),
    p_value_chi2                 DOUBLE PRECISION CHECK (p_value_chi2 BETWEEN 0 AND 1),
    p_value_fisher               DOUBLE PRECISION CHECK (p_value_fisher BETWEEN 0 AND 1),
    p_value_holm                 DOUBLE PRECISION CHECK (p_value_holm BETWEEN 0 AND 1),
    p_value_bh                   DOUBLE PRECISION CHECK (p_value_bh BETWEEN 0 AND 1),
    est_incremental_retained     DOUBLE PRECISION,
    est_incremental_revenue_inr  NUMERIC(16, 2),
    est_incremental_margin_inr   NUMERIC(16, 2),
    campaign_cost_inr            NUMERIC(14, 2) CHECK (campaign_cost_inr >= 0),
    est_incremental_profit_inr   NUMERIC(16, 2),
    profit_ci_lower_inr          NUMERIC(16, 2),
    profit_ci_upper_inr          NUMERIC(16, 2),
    roi                          DOUBLE PRECISION,
    sim_expected_profit_inr      NUMERIC(16, 2),   -- simulation truth only
    sim_realized_profit_inr      NUMERIC(16, 2),   -- simulation truth only
    created_at                   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (experiment_id, comparison),
    FOREIGN KEY (experiment_id, is_synthetic)
        REFERENCES experiments (experiment_id, is_synthetic) ON DELETE CASCADE,
    CHECK (is_synthetic OR (sim_expected_profit_inr IS NULL AND sim_realized_profit_inr IS NULL)),
    CHECK (ci_lower IS NULL OR ci_upper IS NULL OR ci_lower <= ci_upper),
    CHECK (boot_ci_lower IS NULL OR boot_ci_upper IS NULL OR boot_ci_lower <= boot_ci_upper)
);