import os
from functools import lru_cache
from typing import Annotated
from uuid import UUID

from confluent_kafka import KafkaException
from fastapi import FastAPI, HTTPException, Query
from psycopg import OperationalError
from pydantic import BaseModel, StringConstraints, field_validator

from src.bus import CREATED, Producer
from src.events import new_comment
from src.storage.repository import Repository

app = FastAPI(title="BEST SOCIAL NETWORK EVER · Модерация", version="1.0")


@lru_cache
def producer() -> Producer:
    return Producer()


@lru_cache
def database() -> Repository:
    return Repository(os.environ["DATABASE_URL"])


class CommentInput(BaseModel):
    comment_id: UUID
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10_000)]

    @field_validator("text")
    @classmethod
    def check_nul(cls, text: str) -> str:
        if "\x00" in text:
            raise ValueError("Текст содержит нулевой символ")
        return text


@app.get("/post")
def post():
    return database().post()


@app.post("/comments", status_code=202)
def submit(comment: CommentInput):
    event = new_comment(comment.text, "me", "Админ", "manual", comment.comment_id)
    try:
        producer().send(CREATED, event)
    except (KafkaException, BufferError) as exc:
        raise HTTPException(503, "Kafka временно недоступна") from exc
    return {"comment_id": comment.comment_id, "status": "pending"}


@app.get("/comments")
def comments(limit: Annotated[int, Query(ge=1, le=100)] = 50, before: UUID | None = None):
    rows = database().comments(limit + 1, before)
    cursor = rows[limit - 1]["comment_id"] if len(rows) > limit else None
    return {"items": rows[:limit], "next_cursor": cursor}


@app.get("/comments/{comment_id}")
def comment(comment_id: UUID):
    row = database().comment(comment_id)
    if row is None:
        raise HTTPException(404, "Комментарий ещё не появился в ленте")
    return row


@app.get("/health/live")
def live():
    return {"status": "ok"}


@app.get("/health/ready")
def ready():
    try:
        database().ping()
        producer().ping()
    except (OperationalError, KafkaException) as exc:
        raise HTTPException(503, "Нет связи с PostgreSQL или Kafka") from exc
    return {"status": "ready"}


@lru_cache
def analytics_database():
    from src.storage.analytics import AnalyticsRepository
    return AnalyticsRepository(os.environ['DATABASE_URL'])


@lru_cache
def registry_database():
    from src.training.registry_repository import from_environment
    return from_environment()


@app.get('/analytics/overview')
def analytics_overview(hours: Annotated[int, Query(ge=1, le=720)] = 24,
                       source: str | None = None, version: str | None = None):
    return analytics_database().get_overview(hours, source, version)


@app.get('/analytics/volume')
def analytics_volume(hours: Annotated[int, Query(ge=1, le=720)] = 24,
                     source: str | None = None, version: str | None = None):
    return analytics_database().get_volume_series(hours, source, version)


@app.get('/analytics/scores')
def analytics_scores(hours: Annotated[int, Query(ge=1, le=720)] = 24,
                     source: str | None = None, version: str | None = None):
    return analytics_database().get_score_distribution(hours, source, version)


@app.get('/analytics/training-data')
def analytics_training_data():
    return analytics_database().get_training_data_status()


@app.get('/analytics/versions')
def analytics_versions():
    return analytics_database().get_versions()


@app.get('/training/runs')
def training_runs():
    return registry_database().list_training_runs()


@app.get('/training/runs/{run_id}')
def training_run(run_id: str):
    result = registry_database().get_run_details(run_id)
    if result is None:
        raise HTTPException(404, 'Запуск не найден')
    return result


@app.get('/models/metrics')
def model_metrics():
    repository = registry_database()
    with repository.connect() as db:
        rows = db.execute("SELECT *, evaluated_at AS started_at FROM model_quality WHERE metrics->>'scope' = 'fixed' ORDER BY evaluated_at DESC LIMIT 100").fetchall()
    return {'selected': repository.selected_version(), 'items': rows}
