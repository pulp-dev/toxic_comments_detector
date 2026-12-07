import os
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from src.assets import ModelRegistry
from src.training.data_repository import TrainingRepository
from src.training.registry_repository import RegistryRepository


def ensure_database(dsn):
    parameters = conninfo_to_dict(dsn)
    name = parameters['dbname']
    parameters['dbname'] = 'postgres'
    with psycopg.connect(make_conninfo(**parameters), autocommit=True) as db:
        if not db.execute('SELECT 1 FROM pg_database WHERE datname = %s', (name,)).fetchone():
            db.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))


def prepare_training():
    dsn = os.environ['REGISTRY_DATABASE_URL']
    ensure_database(dsn)
    registry = RegistryRepository(dsn)
    registry.create_schema()
    artifacts = ModelRegistry(Path(os.getenv('MODEL_REGISTRY_DIR', 'model_registry')))
    directory, manifest = artifacts.latest()
    registry.register_initial(directory, manifest)
    data = TrainingRepository(os.environ['DATABASE_URL'])
    data.prepare(Path(os.getenv('DATASET_DIR', 'dataset')),
                 int(os.getenv('DATASET_SEED', '42')),
                 float(os.getenv('VALIDATION_FRACTION', '0.1')),
                 int(os.getenv('INITIAL_TRAIN_SIZE', '5000')))
    from src.session import read_session
    registry.reset_session(read_session(), artifacts.root)
    provision_reader()


def provision_reader():
    password = os.getenv('GRAFANA_DB_PASSWORD', 'local-reader')
    with psycopg.connect(os.environ['DATABASE_URL'], autocommit=True) as db:
        if not db.execute("SELECT 1 FROM pg_roles WHERE rolname = 'grafana_reader'").fetchone():
            db.execute('CREATE ROLE grafana_reader LOGIN')
        db.execute(sql.SQL('ALTER ROLE grafana_reader PASSWORD {}').format(sql.Literal(password)))
    for dsn in (os.environ['DATABASE_URL'], os.environ['REGISTRY_DATABASE_URL']):
        with psycopg.connect(dsn) as db:
            db.execute('GRANT USAGE ON SCHEMA public TO grafana_reader')
            db.execute('GRANT SELECT ON ALL TABLES IN SCHEMA public TO grafana_reader')
            db.execute('ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO grafana_reader')
