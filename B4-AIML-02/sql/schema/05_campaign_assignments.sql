SET search_path TO churnshield;

CREATE TABLE campaign_assignments (
    assignment_id      BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    campaign_id        BIGINT NOT NULL,
    is_synthetic       BOOLEAN NOT NULL DEFAULT TRUE,
    customer_id        TEXT NOT NULL REFERENCES customers (customer_id) ON DELETE CASCADE,
    offer_id           SMALLINT NOT NULL REFERENCES offers (offer_id),
    estimated_uplift   DOUBLE PRECISION CHECK (estimated_uplift BETWEEN -1 AND 1),
    churn_probability  DOUBLE PRECISION CHECK (churn_probability BETWEEN 0 AND 1),
    clv_inr            NUMERIC(12, 2) CHECK (clv_inr >= 0),
    cost_inr           NUMERIC(10, 2) NOT NULL CHECK (cost_inr >= 0),
    expected_value_inr NUMERIC(14, 2),
    net_value_inr      NUMERIC(14, 2),
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (campaign_id, customer_id),   -- one offer per customer per campaign
    FOREIGN KEY (campaign_id, is_synthetic)
        REFERENCES campaigns (campaign_id, is_synthetic) ON DELETE CASCADE
);