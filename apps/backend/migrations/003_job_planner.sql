ALTER TABLE jobs
    ADD COLUMN planner text NOT NULL DEFAULT 'geometry'
    CHECK (planner IN ('geometry', 'physics'));
