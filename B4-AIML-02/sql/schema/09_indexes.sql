SET search_path TO churnshield;

CREATE INDEX idx_assignments_customer  ON campaign_assignments (customer_id);
CREATE INDEX idx_assignments_offer     ON campaign_assignments (offer_id);
CREATE INDEX idx_participants_customer ON experiment_participants (customer_id);
CREATE INDEX idx_participants_offer    ON experiment_participants (offer_id);
CREATE INDEX idx_results_offer         ON experiment_results (offer_id);
CREATE INDEX idx_experiments_campaign  ON experiments (campaign_id, is_synthetic);