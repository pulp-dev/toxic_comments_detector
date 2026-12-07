import os
from pathlib import Path

from psycopg.types.json import Jsonb

from src.storage.repository import Repository


class RegistryRepository(Repository):
    def create_schema(self):
        with self.connect() as db:
            db.execute(Path(__file__).with_name('registry_schema.sql').read_text())

    def register_initial(self, directory, manifest):
        with self.connect() as db:
            db.execute('INSERT INTO model_versions (version, artifact_path, manifest) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING',
                       (manifest['version'], str(directory), Jsonb(manifest)))
            db.execute('INSERT INTO model_selection (id, version) VALUES (1, %s) ON CONFLICT DO NOTHING', (manifest['version'],))

    def selected_version(self):
        with self.connect() as db:
            return db.execute('SELECT version FROM model_selection WHERE id = 1').fetchone()['version']

    def create_run(self, run_id, base, parameters):
        with self.connect() as db:
            db.execute("INSERT INTO training_runs (run_id, status, base_version, parameters, protocol) VALUES (%s, 'running', %s, %s, %s) ON CONFLICT DO NOTHING",
                       (run_id, base, Jsonb(parameters), parameters.get('protocol', 1)))
            return db.execute('SELECT * FROM training_runs WHERE run_id = %s', (run_id,)).fetchone()

    def save_snapshot(self, run_id, snapshot):
        with self.connect() as db:
            db.execute('UPDATE training_runs SET snapshot = %s WHERE run_id = %s', (Jsonb(snapshot), run_id))

    def record_epoch_metrics(self, run_id, epoch, metrics):
        with self.connect() as db:
            db.execute('INSERT INTO epoch_metrics VALUES (%s, %s, %s) ON CONFLICT (run_id, epoch) DO UPDATE SET metrics = EXCLUDED.metrics',
                       (run_id, epoch, Jsonb(metrics)))

    def save_evaluation(self, run_id, version, checksum, metrics):
        self.save_quality(version, checksum, metrics)
        with self.connect() as db:
            db.execute('INSERT INTO evaluation_metrics VALUES (%s, %s, %s, %s) ON CONFLICT (run_id, version) DO UPDATE SET metrics = EXCLUDED.metrics, dataset_checksum = EXCLUDED.dataset_checksum',
                       (run_id, version, checksum, Jsonb(metrics)))

    def finish_run(self, run_id, status, reason):
        with self.connect() as db:
            db.execute('UPDATE training_runs SET status = %s, reason = %s, finished_at = now() WHERE run_id = %s', (status, reason, run_id))
            if status == 'rejected':
                db.execute('UPDATE project_state SET initial_training_done = true WHERE id = 1')

    def publish(self, run_id, base, directory, manifest):
        version = manifest['version']
        with self.connect() as db:
            current = db.execute('SELECT version FROM model_selection WHERE id = 1 FOR UPDATE').fetchone()['version']
            if current == version:
                return
            if current != base:
                raise ValueError('Базовая модель изменилась')
            db.execute('INSERT INTO model_versions (version, parent_version, artifact_path, manifest, run_id) VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING',
                       (version, base, str(directory), Jsonb(manifest), run_id))
            snapshot = db.execute('SELECT snapshot FROM training_runs WHERE run_id = %s', (run_id,)).fetchone()['snapshot']
            ids = (snapshot or {}).get('train', {}).get('trained_example_ids', [])
            db.execute('INSERT INTO learned_examples (example_id, version) SELECT unnest(%s::text[]), %s ON CONFLICT DO NOTHING', (ids, version))
            db.execute('UPDATE model_selection SET version = %s WHERE id = 1', (version,))
            db.execute('UPDATE project_state SET initial_training_done = true WHERE id = 1')
            db.execute("UPDATE training_runs SET status = 'published', candidate_version = %s, reason = 'Качество подтверждено', finished_at = now() WHERE run_id = %s", (version, run_id))

    def record_activation(self, version):
        with self.connect() as db:
            db.execute('INSERT INTO model_activation_events (version) VALUES (%s)', (version,))

    def list_training_runs(self, limit=50):
        with self.connect() as db:
            return db.execute('SELECT * FROM training_runs ORDER BY started_at DESC LIMIT %s', (limit,)).fetchall()

    def get_run_details(self, run_id):
        with self.connect() as db:
            run = db.execute('SELECT * FROM training_runs WHERE run_id = %s', (run_id,)).fetchone()
            if run is None:
                return None
            run['evaluations'] = db.execute('SELECT * FROM evaluation_metrics WHERE run_id = %s ORDER BY version', (run_id,)).fetchall()
            run['epochs'] = db.execute('SELECT epoch, metrics FROM epoch_metrics WHERE run_id = %s ORDER BY epoch', (run_id,)).fetchall()
            return run

    def learned_example_ids(self):
        with self.connect() as db:
            return [row['example_id'] for row in db.execute('SELECT example_id FROM learned_examples')]

    def cached_evaluation(self, version, checksum):
        with self.connect() as db:
            row = db.execute('SELECT metrics FROM model_quality WHERE version = %s AND dataset_checksum = %s', (version, checksum)).fetchone()
            return row['metrics'] if row else None

    def finish_if_running(self, run_id, status, reason):
        with self.connect() as db:
            db.execute("UPDATE training_runs SET status = %s, reason = %s, finished_at = now() WHERE run_id = %s AND status = 'running'", (status, reason, run_id))

    def recover_interrupted(self):
        with self.connect() as db:
            db.execute("UPDATE training_runs SET status = 'cancelled', reason = 'Процесс обучения остановлен', finished_at = now() WHERE status = 'running'")

    def save_quality(self, version, checksum, metrics):
        with self.connect() as db:
            db.execute('INSERT INTO model_quality (version, dataset_checksum, metrics) VALUES (%s, %s, %s) ON CONFLICT (version, dataset_checksum) DO UPDATE SET metrics = EXCLUDED.metrics, evaluated_at = now()',
                       (version, checksum, Jsonb(metrics)))

    def initial_training_done(self):
        with self.connect() as db:
            return db.execute('SELECT initial_training_done FROM project_state WHERE id = 1').fetchone()['initial_training_done']

    def set_stage(self, run_id, stage):
        with self.connect() as db:
            db.execute('UPDATE training_runs SET stage = %s WHERE run_id = %s', (stage, run_id))

    def reset_session(self, session_id, root):
        import shutil

        root = Path(root).resolve()
        runs = root / 'runs'
        if runs.is_symlink():
            raise ValueError('Каталог запусков не должен быть ссылкой')
        with self.connect() as db:
            db.execute('SELECT pg_advisory_xact_lock(731903)')
            state = db.execute('SELECT session_id FROM project_state WHERE id = 1 FOR UPDATE').fetchone()
            if state['session_id'] == session_id:
                return False
            rows = db.execute('SELECT version, artifact_path FROM model_versions').fetchall()
            for row in rows:
                path = Path(row['artifact_path']).resolve()
                if path.is_relative_to(runs):
                    protected = db.execute('SELECT 1 FROM model_selection WHERE version = %s UNION ALL SELECT 1 FROM learned_examples WHERE version = %s LIMIT 1', (row['version'], row['version'])).fetchone()
                    if protected:
                        raise ValueError('Активная модель находится во временном каталоге')
                    db.execute('DELETE FROM model_quality WHERE version = %s', (row['version'],))
                    db.execute('DELETE FROM model_versions WHERE version = %s', (row['version'],))
            db.execute('UPDATE model_versions SET run_id = NULL')
            db.execute('DELETE FROM evaluation_metrics')
            db.execute('DELETE FROM epoch_metrics')
            db.execute('DELETE FROM training_runs')
            db.execute('DELETE FROM model_activation_events')
            if runs.is_dir():
                shutil.rmtree(runs)
            runs.mkdir(parents=True, exist_ok=True)
            db.execute('UPDATE project_state SET session_id = %s WHERE id = 1', (session_id,))
        return True


def from_environment():
    return RegistryRepository(os.environ['REGISTRY_DATABASE_URL'])
