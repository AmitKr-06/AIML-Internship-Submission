SET search_path TO churnshield;

CREATE TABLE campaigns (
    campaign_id    BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    campaign_name  TEXT NOT NULL UNIQUE,
    strategy       TEXT NOT NULL,
    budget_inr     NUMERIC(12, 2) NOT NULL CHECK (budget_inr > 0),
    start_date     DATE,
    end_date       DATE,
    status         TEXT NOT NULL DEFAULT 'draft'
                   CHECK (status IN ('draft', 'planned', 'running', 'completed', 'cancelled')),
    is_synthetic   BOOLEAN NOT NULL DEFAULT TRUE,
    config         JSONB,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (end_date IS NULL OR start_date IS NULL OR end_date >= start_date),
    UNIQUE (campaign_id, is_synthetic)   -- target of the synthetic-flag guard
);
CREATE TRIGGER trg_campaigns_updated BEFORE UPDATE ON campaigns
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();