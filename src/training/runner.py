import hashlib
import logging
import os
import signal
import subprocess
import sys
import threading

from src.training.config import TrainingConfig
from src.training.registry_repository import from_environment

children = {}
children_lock = threading.Lock()
stopping = threading.Event()


def run_key(run_id):
    return hashlib.sha256(run_id.encode()).hexdigest()[:24]


def kill_child(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def supervise_run(run_id):
    config = TrainingConfig.from_environment()
    key = run_key(run_id)
    repository = from_environment()
    existing = repository.get_run_details(key)
    if existing and existing['status'] in ('published', 'rejected', 'skipped', 'cancelled', 'timed_out'):
        return
    repository.create_run(key, repository.selected_version(), config.to_dict())
    try:
        with children_lock:
            if stopping.is_set():
                repository.finish_if_running(key, 'cancelled', 'Сервис останавливается')
                return
            process = subprocess.Popen([sys.executable, '-m', 'src.training.pipeline', '--child', '--run-id', run_id],
                                       start_new_session=True)
            children[key] = process
        process.wait()
        repository.finish_if_running(key, 'failed', 'Процесс завершился без результата')
    except Exception as error:
        repository.finish_if_running(key, 'failed', str(error))
        raise
    finally:
        with children_lock:
            process = children.pop(key, None)
        if process is not None:
            kill_child(process)


def stop_children():
    with children_lock:
        stopping.set()
        processes = list(children.items())
    for key, process in processes:
        kill_child(process)
        from_environment().finish_if_running(key, 'cancelled', 'Процесс обучения остановлен')
