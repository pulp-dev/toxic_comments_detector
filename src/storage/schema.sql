CREATE TABLE IF NOT EXISTS posts (
    post_id text PRIMARY KEY,
    author_name text NOT NULL,
    text text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

INSERT INTO posts (post_id, author_name, text)
VALUES (
    'main',
    'readDonaldDump',
    'БеБеБеБеБе👹'
)
ON CONFLICT (post_id) DO UPDATE SET
    author_name = EXCLUDED.author_name, text = EXCLUDED.text;

CREATE TABLE IF NOT EXISTS comments (
    comment_id uuid PRIMARY KEY,
    post_id text NOT NULL REFERENCES posts (post_id),
    author_id text NOT NULL,
    author_name text NOT NULL,
    source text NOT NULL CHECK (source IN ('manual', 'simulator')),
    text text NOT NULL,
    created_at timestamptz NOT NULL,
    persisted_at timestamptz NOT NULL DEFAULT now(),
    dataset_revision text,
    dataset_split text,
    dataset_row integer,
    true_label smallint,

    status text NOT NULL CHECK (status IN ('pending', 'processed', 'error')),
    scored_at timestamptz,
    toxicity_score double precision,
    is_toxic boolean,
    threshold double precision,
    model_version text,
    chunk_scores double precision[],
    chunk_count integer,
    inference_ms double precision,
    error_code text,
    CHECK ((status = 'processed') = (is_toxic IS NOT NULL)),
    CHECK ((status = 'processed') = (toxicity_score IS NOT NULL))
);

CREATE INDEX IF NOT EXISTS comments_feed_order
ON comments (post_id, created_at DESC, comment_id DESC);
