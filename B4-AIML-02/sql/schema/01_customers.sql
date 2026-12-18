SET search_path TO churnshield;

CREATE TABLE customers (
    customer_id        TEXT PRIMARY KEY,
    data_source        TEXT NOT NULL DEFAULT 'ibm_telco_sample'
                       CHECK (data_source IN ('ibm_telco_sample', 'production')),
    data_split         TEXT CHECK (data_split IN ('train', 'validation', 'test')),  -- NULL allowed only for production rows
    senior_citizen     TEXT NOT NULL CHECK (senior_citizen IN ('Yes', 'No')),
    partner            TEXT NOT NULL CHECK (partner IN ('Yes', 'No')),
    dependents         TEXT NOT NULL CHECK (dependents IN ('Yes', 'No')),
    tenure_months      INTEGER NOT NULL CHECK (tenure_months BETWEEN 0 AND 120),
    multiple_lines     TEXT NOT NULL CHECK (multiple_lines IN ('Yes', 'No', 'No phone service')),
    internet_service   TEXT NOT NULL CHECK (internet_service IN ('DSL', 'Fiber optic', 'No')),
    online_security    TEXT NOT NULL CHECK (online_security IN ('Yes', 'No', 'No internet service')),
    online_backup      TEXT NOT NULL CHECK (online_backup IN ('Yes', 'No', 'No internet service')),
    device_protection  TEXT NOT NULL CHECK (device_protection IN ('Yes', 'No', 'No internet service')),
    tech_support       TEXT NOT NULL CHECK (tech_support IN ('Yes', 'No', 'No internet service')),
    streaming_tv       TEXT NOT NULL CHECK (streaming_tv IN ('Yes', 'No', 'No internet service')),
    streaming_movies   TEXT NOT NULL CHECK (streaming_movies IN ('Yes', 'No', 'No internet service')),
    contract           TEXT NOT NULL CHECK (contract IN ('Month-to-month', 'One year', 'Two year')),
    paperless_billing  TEXT NOT NULL CHECK (paperless_billing IN ('Yes', 'No')),
    payment_method     TEXT NOT NULL CHECK (payment_method IN
                       ('Electronic check', 'Mailed check',
                        'Bank transfer (automatic)', 'Credit card (automatic)')),
    monthly_charges    NUMERIC(8, 2) NOT NULL CHECK (monthly_charges >= 0),
    total_charges      NUMERIC(10, 2) NOT NULL CHECK (total_charges >= 0),
    churned            BOOLEAN,   -- actual label; NULL when unknown (future production data)
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (data_source = 'production' OR data_split IS NOT NULL)
);
CREATE TRIGGER trg_customers_updated BEFORE UPDATE ON customers
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();