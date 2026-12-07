CREATE TABLE IF NOT EXISTS dataset_partitions (
    id integer PRIMARY KEY CHECK (id = 1),
    manifest jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS dataset_examples (
    example_id text PRIMARY KEY,
    text text NOT NULL,
    label smallint NOT NULL CHECK (label IN (0, 1)),
    partition text NOT NULL CHECK (partition IN ('train', 'reserve', 'validation', 'test')),
    dataset_revision text NOT NULL,
    dataset_split text NOT NULL,
    dataset_row integer NOT NULL,
    position integer UNIQUE NOT NULL,
    UNIQUE (dataset_revision, dataset_split, dataset_row)
);
CREATE TABLE IF NOT EXISTS training_examples (
    example_id text PRIMARY KEY REFERENCES dataset_examples(example_id),
    known_at timestamptz NOT NULL DEFAULT now(),
    comment_id uuid
);
CREATE TABLE IF NOT EXISTS simulation_state (
    id integer PRIMARY KEY CHECK (id = 1),
    position integer NOT NULL DEFAULT -1,
    pending jsonb
);
INSERT INTO simulation_state (id) VALUES (1) ON CONFLICT DO NOTHING;

ALTER TABLE dataset_examples ADD COLUMN IF NOT EXISTS sent_at timestamptz;
CREATE INDEX IF NOT EXISTS training_known_order ON training_examples (known_at, example_id);
CREATE TABLE IF NOT EXISTS validation_examples (
    example_id text PRIMARY KEY REFERENCES dataset_examples(example_id)
);
