CREATE TABLE worker_heartbeats (
    id uuid PRIMARY KEY,
    last_seen_at timestamptz NOT NULL,
    ready boolean NOT NULL
);

CREATE INDEX worker_heartbeats_recent ON worker_heartbeats (last_seen_at DESC);
CREATE INDEX jobs_created_history ON jobs (created_at DESC, id DESC);
