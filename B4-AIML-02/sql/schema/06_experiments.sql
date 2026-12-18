SET search_path TO churnshield;

CREATE TABLE experiments (
    experiment_id      BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    experiment_name    TEXT NOT NULL UNIQUE,
    experiment_type    TEXT NOT NULL CHECK (experiment_type IN ('pilot_multi_arm', 'strategy_ab')),
    campaign_id        BIGINT,
    is_synthetic       BOOLEAN NOT NULL DEFAULT TRUE,
    strategy           TEXT,
    budget_inr         NUMERIC(12, 2) CHECK (budget_inr > 0),
    treatment_share    DOUBLE PRECISION CHECK (treatment_share > 0 AND treatment_share < 1),
    randomization_seed INTEGER,
    design_description TEXT,
    config             JSONB,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (experiment_id, is_synthetic),
    FOREIGN KEY (campaign_id, is_synthetic)
        REFERENCES campaigns (campaign_id, is_synthetic) ON DELETE SET NULL (campaign_id)
);
CREATE TRIGGER trg_experiments_updated BEFORE UPDATE ON experiments
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();