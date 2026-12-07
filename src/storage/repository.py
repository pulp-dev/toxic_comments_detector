from pathlib import Path
from uuid import UUID

import psycopg
from psycopg.rows import dict_row


PUBLIC_COLUMNS = """
    comment_id, post_id, author_id,
    CASE WHEN source = 'manual' AND author_id = 'me' THEN 'Админ' ELSE author_name END AS author_name,
    source, text, created_at,
    persisted_at, status, scored_at, toxicity_score, is_toxic, threshold,
    model_version, chunk_scores, chunk_count, inference_ms, error_code
"""

OPTIONAL_FIELDS = (
    "dataset_revision", "dataset_split", "dataset_row", "true_label",
    "scored_at", "toxicity_score", "is_toxic", "threshold", "model_version",
    "chunk_scores", "chunk_count", "inference_ms", "error_code",
)


class Repository:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def connect(self):
        return psycopg.connect(self.dsn, row_factory=dict_row, connect_timeout=5)

    def create_schema(self):
        sql = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
        with self.connect() as db:
            db.execute(sql)
            db.execute((Path(__file__).parents[1] / "training/data_schema.sql").read_text())

    def ping(self):
        with self.connect() as db:
            db.execute("SELECT 1")

    def post(self) -> dict:
        with self.connect() as db:
            return db.execute("""
                SELECT posts.*, (SELECT count(*) FROM comments WHERE post_id = 'main') AS comment_count
                FROM posts WHERE post_id = 'main'
            """).fetchone()

    def comments(self, limit: int = 50, before: UUID | None = None) -> list[dict]:
        # The ID breaks ties when several comments have the same timestamp.
        with self.connect() as db:
            return db.execute(f"""
                SELECT {PUBLIC_COLUMNS} FROM comments
                WHERE post_id = 'main'
                  AND (%(before)s::uuid IS NULL OR (created_at, comment_id) < (
                      SELECT created_at, comment_id FROM comments WHERE comment_id = %(before)s
                  ))
                ORDER BY created_at DESC, comment_id DESC
                LIMIT %(limit)s
            """, {"before": before, "limit": limit}).fetchall()

    def comment(self, comment_id: UUID) -> dict | None:
        with self.connect() as db:
            return db.execute(f"""
                SELECT {PUBLIC_COLUMNS} FROM comments WHERE comment_id = %s
            """, (comment_id,)).fetchone()

    def save(self, event: dict):
        # Both topics carry the original comment. A scored event can arrive first.
        row = dict.fromkeys(OPTIONAL_FIELDS)
        row["status"] = "pending"
        row.update(event)

        with self.connect() as db:
            cursor = db.execute("""
                INSERT INTO comments (
                    comment_id, post_id, author_id, author_name, source, text,
                    created_at, dataset_revision, dataset_split, dataset_row, true_label,
                    status, scored_at, toxicity_score, is_toxic, threshold, model_version,
                    chunk_scores, chunk_count, inference_ms, error_code
                ) VALUES (
                    %(comment_id)s, %(post_id)s, %(author_id)s, %(author_name)s, %(source)s,
                    %(text)s, %(created_at)s, %(dataset_revision)s, %(dataset_split)s,
                    %(dataset_row)s, %(true_label)s, %(status)s, %(scored_at)s,
                    %(toxicity_score)s, %(is_toxic)s, %(threshold)s, %(model_version)s,
                    %(chunk_scores)s, %(chunk_count)s, %(inference_ms)s, %(error_code)s
                )
                ON CONFLICT (comment_id) DO UPDATE SET
                    status = EXCLUDED.status,
                    scored_at = EXCLUDED.scored_at,
                    toxicity_score = EXCLUDED.toxicity_score,
                    is_toxic = EXCLUDED.is_toxic,
                    threshold = EXCLUDED.threshold,
                    model_version = EXCLUDED.model_version,
                    chunk_scores = EXCLUDED.chunk_scores,
                    chunk_count = EXCLUDED.chunk_count,
                    inference_ms = EXCLUDED.inference_ms,
                    error_code = EXCLUDED.error_code
                WHERE EXCLUDED.status <> 'pending' AND comments.status <> 'processed'
                  AND comments.text = EXCLUDED.text AND comments.author_id = EXCLUDED.author_id
            """, row)

            changed = cursor.rowcount
            if event.get("source") == "simulator" and all(event.get(key) is not None for key in ("dataset_revision", "dataset_split", "dataset_row", "true_label")):
                db.execute("""
                    INSERT INTO training_examples (example_id, comment_id)
                    SELECT d.example_id, c.comment_id FROM dataset_examples d
                    JOIN comments c ON c.comment_id = %(comment_id)s
                    WHERE (%(example_id)s::text IS NULL OR d.example_id = %(example_id)s) AND d.partition = 'reserve'
                      AND d.dataset_revision = %(dataset_revision)s
                      AND d.dataset_split = %(dataset_split)s AND d.dataset_row = %(dataset_row)s
                      AND d.text = %(text)s AND d.label = %(true_label)s
                      AND c.text = d.text AND c.source = 'simulator'
                    ON CONFLICT DO NOTHING
                """, {**event, "example_id": event.get("example_id")})
            return changed
