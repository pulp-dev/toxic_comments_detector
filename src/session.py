import json
import os
import signal
import shutil
from pathlib import Path
from threading import Event
from uuid import uuid4


def read_session():
    return json.loads(Path(os.getenv('PROJECT_SESSION_FILE', '/app/runtime/session.json')).read_text())['id']


def remove_entry(path):
    if path.is_symlink() or not path.is_dir():
        path.unlink()
    else:
        shutil.rmtree(path)


def reset_data():
    for name in ('postgres', 'kafka', 'airflow-state', 'airflow-logs', 'prometheus', 'grafana'):
        directory = Path('/reset') / name
        if not directory.is_dir() or directory.is_symlink():
            raise RuntimeError(f'Не подключён том для сброса: {name}')
        for entry in directory.iterdir():
            remove_entry(entry)
        print(f'Очищено: {name}', flush=True)
    registry = Path('/app/model_registry')
    for entry in registry.iterdir():
        if entry.name != 'versions':
            remove_entry(entry)
    versions = registry / 'versions'
    if versions.is_symlink():
        raise RuntimeError('Каталог моделей не должен быть ссылкой')
    if versions.is_dir():
        for entry in versions.iterdir():
            if entry.name != 'initial':
                remove_entry(entry)
    print('Сброс данных завершён', flush=True)


def main():
    path = Path(os.getenv('PROJECT_SESSION_FILE', '/app/runtime/session.json'))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    reset_data()
    state = {'id': uuid4().hex, 'process_start': Path('/proc/1/stat').read_text().split()[21]}
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state))
    temporary.replace(path)
    stopped = Event()
    signal.signal(signal.SIGTERM, lambda *args: stopped.set())
    signal.signal(signal.SIGINT, lambda *args: stopped.set())
    stopped.wait()


if __name__ == '__main__':
    main()
