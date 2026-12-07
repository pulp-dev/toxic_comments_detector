import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.training.runner import run_key, supervise_run, stop_children, stopping
from src.training.registry_repository import from_environment

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


@asynccontextmanager
async def lifespan(app):
    stopping.clear()
    from_environment().recover_interrupted()
    try:
        yield
    finally:
        stop_children()


app = FastAPI(title='Обучение', lifespan=lifespan)
active = set()
mutex = threading.Lock()


class Request(BaseModel):
    run_id: str = Field(min_length=1, max_length=200)


@app.post('/runs', status_code=202)
def start_run(request: Request):
    key = run_key(request.run_id)
    with mutex:
        if active and key not in active:
            raise HTTPException(409, 'Обучение уже идёт')
        if key not in active:
            active.add(key)

            def execute():
                try:
                    supervise_run(request.run_id)
                except Exception:
                    logging.exception('Ошибка обучения')
                finally:
                    with mutex:
                        active.discard(key)

            threading.Thread(target=execute, daemon=True).start()
    return {'run_id': key}


@app.get('/runs/{run_id}')
def get_run(run_id: str):
    record = from_environment().get_run_details(run_id)
    with mutex:
        running = run_id in active
    return {'active': running, 'run': record}


@app.get('/health')
def health():
    return {'status': 'ok'}
