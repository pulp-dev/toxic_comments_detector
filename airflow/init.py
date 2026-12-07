import io
import json
import os
import shutil
import sys
from contextlib import redirect_stdout
from pathlib import Path


def run_command(arguments, capture=False):
    from airflow.__main__ import main

    previous = sys.argv
    sys.argv = ['airflow', *arguments]
    output = io.StringIO()
    try:
        if capture:
            with redirect_stdout(output):
                main()
        else:
            main()
    finally:
        sys.argv = previous
    return output.getvalue()


print('Инициализация: миграция БД', flush=True)
run_command(['db', 'migrate'])
print('Инициализация: пользователь admin', flush=True)
users = run_command(['users', 'list', '--output', 'json'], capture=True)
parsed = None
for index, character in enumerate(users):
    if character == '[':
        try:
            value, _ = json.JSONDecoder().raw_decode(users[index:])
            if isinstance(value, list):
                parsed = value
                break
        except json.JSONDecodeError:
            pass
if parsed is None:
    raise RuntimeError('Не удалось прочитать пользователей Airflow')
if not any(user['username'] == 'admin' for user in parsed):
    run_command(['users', 'create', '--username', 'admin', '--password',
                 os.getenv('AIRFLOW_ADMIN_PASSWORD', 'admin'), '--firstname', 'Admin',
                 '--lastname', 'Local', '--role', 'Admin', '--email', 'admin@localhost.local'])

from airflow.models import DagModel, DagRun, TaskInstance
from airflow.utils.session import create_session

session_id = json.loads(Path('/app/runtime/session.json').read_text())['id']
marker = Path('/opt/airflow/state/session.txt')
if not marker.exists() or marker.read_text().strip() != session_id:
    print('Инициализация: очистка истории', flush=True)
    for dag_id in ('retrain_toxicity', 'retrain_toxicity_v2'):
        with create_session() as session:
            session.query(TaskInstance).filter(
                TaskInstance.dag_id == dag_id,
                TaskInstance.state.in_(['running', 'queued', 'restarting', 'deferred']),
            ).update({TaskInstance.state: 'failed'}, synchronize_session=False)
            session.query(DagRun).filter(
                DagRun.dag_id == dag_id, DagRun.state.in_(['running', 'queued']),
            ).update({DagRun.state: 'failed'}, synchronize_session=False)
            exists = session.query(DagModel).filter(DagModel.dag_id == dag_id).first() is not None
        if exists:
            run_command(['dags', 'delete', '--yes', dag_id])
        log_directory = Path('/opt/airflow/logs') / ('dag_id=' + dag_id)
        if log_directory.is_dir():
            shutil.rmtree(log_directory)
    temporary = marker.with_suffix('.tmp')
    temporary.write_text(session_id + '\n')
    temporary.replace(marker)
print('Инициализация завершена', flush=True)
