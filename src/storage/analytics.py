from src.storage.repository import Repository


class AnalyticsRepository(Repository):
    def get_overview(self, hours=24, source=None, version=None):
        with self.connect() as db:
            return db.execute("""
                SELECT count(*) AS total,
                    count(*) FILTER (WHERE status = 'pending') AS pending,
                    count(*) FILTER (WHERE status = 'error') AS errors,
                    count(*) FILTER (WHERE status = 'processed') AS processed,
                    avg(is_toxic::int) AS toxic_ratio,
                    avg(inference_ms) AS inference_ms
                FROM comments WHERE created_at >= now() - make_interval(hours => %(hours)s)
                  AND (%(source)s::text IS NULL OR source = %(source)s)
                  AND (%(version)s::text IS NULL OR model_version = %(version)s)
            """, dict(hours=hours, source=source, version=version)).fetchone()

    def get_volume_series(self, hours=24, source=None, version=None):
        with self.connect() as db:
            return db.execute("""
                SELECT date_trunc('minute', created_at) AS time, count(*) AS count,
                    count(*) FILTER (WHERE is_toxic) AS toxic
                FROM comments WHERE created_at >= now() - make_interval(hours => %(hours)s)
                  AND (%(source)s::text IS NULL OR source = %(source)s)
                  AND (%(version)s::text IS NULL OR model_version = %(version)s)
                GROUP BY 1 ORDER BY 1
            """, dict(hours=hours, source=source, version=version)).fetchall()

    def get_score_distribution(self, hours=24, source=None, version=None):
        with self.connect() as db:
            return db.execute("""
                SELECT least(19, floor(toxicity_score * 20)) / 20.0 AS score, count(*) AS count
                FROM comments WHERE status = 'processed'
                  AND created_at >= now() - make_interval(hours => %(hours)s)
                  AND (%(source)s::text IS NULL OR source = %(source)s)
                  AND (%(version)s::text IS NULL OR model_version = %(version)s)
                GROUP BY 1 ORDER BY 1
            """, dict(hours=hours, source=source, version=version)).fetchall()

    def get_training_data_status(self):
        with self.connect() as db:
            result = db.execute("""
                SELECT count(*) FILTER (WHERE d.partition = 'train') AS initial,
                    count(*) FILTER (WHERE t.comment_id IS NOT NULL) AS received,
                    count(*) FILTER (WHERE d.partition = 'reserve' AND t.example_id IS NULL) AS remaining,
                    (SELECT count(*) FROM validation_examples) AS validation,
                    count(*) FILTER (WHERE d.partition = 'test') AS test,
                    count(t.example_id) AS train
                FROM dataset_examples d LEFT JOIN training_examples t USING (example_id)
            """).fetchone()
            return result

    def get_versions(self):
        with self.connect() as db:
            return [row['model_version'] for row in db.execute('SELECT DISTINCT model_version FROM comments WHERE model_version IS NOT NULL ORDER BY 1')]
