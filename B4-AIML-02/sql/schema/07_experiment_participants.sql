SET search_path TO churnshield;

CREATE TABLE experiment_participants (
    participant_id    BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    experiment_id     BIGINT NOT NULL,
    is_synthetic      BOOLEAN NOT NULL DEFAULT TRUE,
    customer_id       TEXT NOT NULL REFERENCES customers (customer_id) ON DELETE CASCADE,
    offer_id          SMALLINT REFERENCES offers (offer_id),   -- NULL for pilot control arm
    arm               TEXT NOT NULL CHECK (arm IN ('treatment', 'control')),
    retained          BOOLEAN NOT NULL,
    churn_probability DOUBLE PRECISION CHECK (churn_probability BETWEEN 0 AND 1),
    clv_inr           NUMERIC(12, 2) CHECK (clv_inr >= 0),
    cost_inr          NUMERIC(10, 2) CHECK (cost_inr >= 0),
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (experiment_id, customer_id),
    FOREIGN KEY (experiment_id, is_synthetic)
        REFERENCES experiments (experiment_id, is_synthetic) ON DELETE CASCADE
);