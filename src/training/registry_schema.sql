CREATE TABLE IF NOT EXISTS training_runs (
    run_id text PRIMARY KEY,
    status text NOT NULL,
    base_version text NOT NULL,
    candidate_version text,
    parameters jsonb NOT NULL,
    snapshot jsonb,
    reason text,
    started_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz
);
CREATE TABLE IF NOT EXISTS model_versions (
    version text PRIMARY KEY,
    parent_version text,
    artifact_path text NOT NULL,
    manifest jsonb NOT NULL,
    run_id text REFERENCES training_runs(run_id),
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS model_selection (
    id integer PRIMARY KEY CHECK (id = 1),
    version text NOT NULL REFERENCES model_versions(version)
);
CREATE TABLE IF NOT EXISTS evaluation_metrics (
    run_id text NOT NULL REFERENCES training_runs(run_id),
    version text NOT NULL,
    dataset_checksum text NOT NULL,
    metrics jsonb NOT NULL,
    PRIMARY KEY (run_id, version)
);
CREATE TABLE IF NOT EXISTS epoch_metrics (
    run_id text NOT NULL REFERENCES training_runs(run_id),
    epoch integer NOT NULL,
    metrics jsonb NOT NULL,
    PRIMARY KEY (run_id, epoch)
);
CREATE TABLE IF NOT EXISTS model_activation_events (
    id bigserial PRIMARY KEY,
    version text NOT NULL,
    activated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS learned_examples (
    example_id text PRIMARY KEY,
    version text NOT NULL REFERENCES model_versions(version)
);
CREATE INDEX IF NOT EXISTS evaluation_cache ON evaluation_metrics (version, dataset_checksum);
ALTER TABLE training_runs ADD COLUMN IF NOT EXISTS stage text;
ALTER TABLE training_runs ADD COLUMN IF NOT EXISTS protocol integer NOT NULL DEFAULT 1;
CREATE TABLE IF NOT EXISTS model_quality (
    version text NOT NULL,
    dataset_checksum text NOT NULL,
    metrics jsonb NOT NULL,
    evaluated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (version, dataset_checksum)
);
CREATE TABLE IF NOT EXISTS project_state (
    id integer PRIMARY KEY CHECK (id = 1),
    session_id text,
    initial_training_done boolean NOT NULL DEFAULT false
);
INSERT INTO project_state (id, initial_training_done)
SELECT 1, EXISTS(SELECT 1 FROM learned_examples) ON CONFLICT DO NOTHING;
