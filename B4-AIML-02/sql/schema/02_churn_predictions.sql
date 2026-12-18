SET search_path TO churnshield;

CREATE TABLE churn_predictions (
    prediction_id       BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer_id         TEXT NOT NULL
                        REFERENCES customers(customer_id)
                        ON DELETE CASCADE,
    model_name          TEXT NOT NULL,
    model_version       TEXT NOT NULL,
    score_type          TEXT NOT NULL
                        CHECK (score_type IN ('out_of_fold', 'holdout')),
    churn_probability   DOUBLE PRECISION NOT NULL
                        CHECK (churn_probability BETWEEN 0 AND 1),
    threshold           DOUBLE PRECISION NOT NULL
                        CHECK (threshold BETWEEN 0 AND 1),
    predicted_churn     BOOLEAN NOT NULL,
    predicted_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE (customer_id, model_version)
);