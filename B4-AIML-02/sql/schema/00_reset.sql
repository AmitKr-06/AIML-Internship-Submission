DROP SCHEMA IF EXISTS churnshield CASCADE;
CREATE SCHEMA churnshield AUTHORIZATION churnshield_user;
SET search_path TO churnshield;

CREATE OR REPLACE FUNCTION set_updated_at() RETURNS trigger AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;