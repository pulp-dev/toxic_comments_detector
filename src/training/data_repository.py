import json
import os
from pathlib import Path
from uuid import uuid4

from psycopg.types.json import Jsonb

from src.assets import DATASET_REVISION
from src.events import new_comment
from src.simulator.names import author_name
from src.storage.repository import Repository
from src.training.data import prepare_partitions


class TrainingRepository(Repository):
    def prepare(self, directory, seed=42, validation_fraction=0.1, initial_size=5000):
        with self.connect() as db:
            db.execute('SELECT pg_advisory_xact_lock(731901)')
            existing = db.execute('SELECT manifest FROM dataset_partitions WHERE id = 1').fetchone()
            if existing:
                expected = dict(revision=DATASET_REVISION, seed=seed, validation_fraction=validation_fraction)
                if any(existing['manifest'][key] != value for key, value in expected.items()):
                    raise ValueError('Разбиение уже создано с другими параметрами')
                self.seed_initial(db, initial_size)
                self.seed_validation(db)
                return db.execute('SELECT manifest FROM dataset_partitions WHERE id = 1').fetchone()['manifest']
            rows, manifest = prepare_partitions(directory, seed, validation_fraction)
            with db.cursor().copy('COPY dataset_examples (example_id, text, label, partition, dataset_revision, dataset_split, dataset_row, position) FROM STDIN') as copy:
                for position, row in enumerate(rows):
                    copy.write_row((row['example_id'], row['text'], row['label'], row['partition'],
                                    manifest['revision'], row['dataset_split'], row['dataset_row'], position))
            db.execute('INSERT INTO dataset_partitions (id, manifest) VALUES (1, %s)', (Jsonb(manifest),))
            self.seed_initial(db, initial_size)
            self.seed_validation(db)
            return db.execute('SELECT manifest FROM dataset_partitions WHERE id = 1').fetchone()['manifest']

    def seed_validation(self, db):
        if db.execute('SELECT 1 FROM validation_examples LIMIT 1').fetchone():
            return
        rows = db.execute("SELECT example_id, label FROM dataset_examples WHERE partition = 'validation' ORDER BY example_id").fetchall()
        size = min(5000, len(rows))
        groups = [[row['example_id'] for row in rows if row['label'] == label] for label in (0, 1)]
        if not all(groups):
            raise ValueError('Для валидации нужны оба класса')
        negative = min(len(groups[0]), max(1, min(size - 1, round(size * len(groups[0]) / len(rows)))))
        positive = min(len(groups[1]), size - negative)
        negative = size - positive
        selected = groups[0][:negative] + groups[1][:positive]
        db.execute('INSERT INTO validation_examples SELECT unnest(%s::text[])', (selected,))

    def seed_initial(self, db, initial_size):
        manifest = db.execute('SELECT manifest FROM dataset_partitions WHERE id = 1').fetchone()['manifest']
        if manifest.get('protocol') == 3:
            if manifest.get('initial_size') != initial_size:
                raise ValueError('Начальная выборка уже создана с другим размером')
            return
        db.execute("UPDATE dataset_examples SET partition = 'reserve' WHERE partition = 'train'")
        db.execute("""
            INSERT INTO training_examples (example_id, comment_id, known_at)
            SELECT DISTINCT ON (d.example_id) d.example_id, c.comment_id, c.persisted_at
            FROM dataset_examples d JOIN comments c
              ON c.dataset_revision = d.dataset_revision AND c.dataset_split = d.dataset_split
             AND c.dataset_row = d.dataset_row AND c.text = d.text AND c.true_label = d.label
            WHERE d.partition = 'reserve' AND c.source = 'simulator'
            ORDER BY d.example_id, c.persisted_at, c.comment_id
            ON CONFLICT (example_id) DO UPDATE SET
                comment_id = COALESCE(training_examples.comment_id, EXCLUDED.comment_id),
                known_at = CASE WHEN training_examples.comment_id IS NULL THEN EXCLUDED.known_at ELSE training_examples.known_at END
        """)
        db.execute('DELETE FROM training_examples WHERE comment_id IS NULL')
        pending = db.execute("SELECT pending->>'example_id' AS example_id FROM simulation_state WHERE id = 1 FOR UPDATE").fetchone()['example_id']
        counts = {row['label']: row['n'] for row in db.execute(
            "SELECT label, count(*) AS n FROM dataset_examples WHERE partition = 'reserve' AND example_id IS DISTINCT FROM %s GROUP BY label", (pending,))}
        if set(counts) != {0, 1} or sum(counts.values()) < initial_size:
            raise ValueError('Недостаточно уникальных примеров для начального train')
        negative = min(counts[0], max(1, min(initial_size - 1, round(initial_size * counts[0] / sum(counts.values())))))
        positive = min(counts[1], initial_size - negative)
        negative = initial_size - positive
        selected = []
        for label, limit in ((0, negative), (1, positive)):
            rows = db.execute("""
                SELECT d.example_id FROM dataset_examples d LEFT JOIN training_examples t USING (example_id)
                WHERE d.partition = 'reserve' AND d.label = %s AND d.example_id IS DISTINCT FROM %s
                ORDER BY (t.example_id IS NOT NULL OR d.sent_at IS NOT NULL), d.position LIMIT %s
            """, (label, pending, limit)).fetchall()
            selected.extend(row['example_id'] for row in rows)
        if len(selected) != initial_size:
            raise ValueError('Не удалось собрать начальную выборку')
        db.execute("UPDATE dataset_examples SET partition = 'train' WHERE example_id = ANY(%s::text[])", (selected,))
        db.execute("INSERT INTO training_examples (example_id, known_at) SELECT unnest(%s::text[]), '1970-01-01'::timestamptz ON CONFLICT DO NOTHING", (selected,))
        manifest.update(protocol=3, initial_size=initial_size)
        manifest.pop('incremental_migrated', None)
        db.execute('UPDATE dataset_partitions SET manifest = %s WHERE id = 1', (Jsonb(manifest),))

    def get_or_create_pending_event(self):
        with self.connect() as db:
            state = db.execute('SELECT * FROM simulation_state WHERE id = 1 FOR UPDATE').fetchone()
            if state['pending']:
                return state['pending']
            row = db.execute("SELECT * FROM dataset_examples WHERE partition = 'reserve' AND sent_at IS NULL AND NOT EXISTS (SELECT 1 FROM training_examples t WHERE t.example_id = dataset_examples.example_id) ORDER BY position LIMIT 1").fetchone()
            if row is None:
                return None
            event = new_comment(row['text'], 'reader-' + row['example_id'][:12],
                                author_name(row['example_id']), 'simulator', uuid4())
            event.update(dataset_revision=row['dataset_revision'], dataset_split=row['dataset_split'],
                         dataset_row=row['dataset_row'], true_label=row['label'],
                         example_id=row['example_id'], simulation_position=row['position'])
            db.execute('UPDATE simulation_state SET pending = %s WHERE id = 1', (Jsonb(event),))
            return event

    def mark_delivered(self, event):
        with self.connect() as db:
            db.execute('UPDATE dataset_examples SET sent_at = COALESCE(sent_at, now()) WHERE example_id = %s', (event['example_id'],))
            db.execute("UPDATE simulation_state SET position = %s, pending = NULL WHERE id = 1 AND pending->>'comment_id' = %s",
                       (event['simulation_position'], event['comment_id']))

    def count_known_examples(self):
        with self.connect() as db:
            return db.execute('SELECT count(*) AS n FROM training_examples').fetchone()['n']

    def snapshot_rows(self, train_limit=5000, initial_only=False):
        with self.connect() as db:
            db.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
            train = db.execute("""
                SELECT d.example_id, d.text, d.label FROM dataset_examples d
                JOIN training_examples t USING (example_id)
                WHERE (d.partition = 'train' OR (d.partition = 'reserve' AND t.comment_id IS NOT NULL))
                  AND (NOT %s OR d.partition = 'train')
                ORDER BY t.known_at DESC, d.example_id LIMIT %s
            """, (initial_only, train_limit)).fetchall()
            validation = db.execute("SELECT d.example_id, d.text, d.label FROM dataset_examples d JOIN validation_examples v USING (example_id) ORDER BY d.example_id").fetchall()
        return train, validation

    def export_training_snapshot(self, directory, excluded_ids=(), train_limit=5000, initial_only=False):
        import hashlib

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        train, validation = self.snapshot_rows(train_limit, initial_only)
        manifest = {}
        for name, rows in (('train', train), ('validation', validation)):
            path = directory / f'{name}.jsonl'
            digest = hashlib.sha256()
            temporary = path.with_suffix('.tmp')
            with temporary.open('wb') as output:
                for row in rows:
                    line = (json.dumps(row, ensure_ascii=False) + '\n').encode()
                    output.write(line)
                    digest.update(line)
            temporary.replace(path)
            manifest[name] = dict(path=str(path), count=len(rows), sha256=digest.hexdigest(),
                                  example_ids=[row['example_id'] for row in rows])
        learned = set(excluded_ids)
        manifest['train']['new_example_ids'] = [key for key in manifest['train']['example_ids'] if key not in learned]
        manifest['validation']['scope'] = 'fixed'
        temporary = directory / 'manifest.tmp'
        temporary.write_text(json.dumps(manifest))
        temporary.replace(directory / 'manifest.json')
        return manifest


def from_environment():
    return TrainingRepository(os.environ['DATABASE_URL'])
