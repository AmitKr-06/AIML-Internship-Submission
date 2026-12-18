SET search_path TO churnshield;

CREATE TABLE offers (
    offer_id                   SMALLINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    offer_code                 TEXT NOT NULL UNIQUE,
    offer_name                 TEXT NOT NULL,
    offer_type                 TEXT NOT NULL CHECK (offer_type IN ('discount', 'service_upgrade')),
    discount_pct               NUMERIC(5, 2) CHECK (discount_pct BETWEEN 0 AND 100),
    unit_cost_inr              NUMERIC(10, 2) NOT NULL CHECK (unit_cost_inr >= 0),
    cost_is_illustrative       BOOLEAN NOT NULL DEFAULT TRUE,
    requires_internet          BOOLEAN NOT NULL DEFAULT FALSE,
    excludes_two_year_contract BOOLEAN NOT NULL DEFAULT TRUE,
    description                TEXT,
    is_active                  BOOLEAN NOT NULL DEFAULT TRUE,
    created_at                 TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at                 TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK ((offer_type = 'discount') = (discount_pct IS NOT NULL))   -- discounts need a percentage, upgrades must not have one
);
CREATE TRIGGER trg_offers_updated BEFORE UPDATE ON offers
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();