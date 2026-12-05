import os
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from src.storage.repository import Repository


@pytest.fixture
def repo():
    dsn = os.getenv("TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("Set TEST_DATABASE_URL to run the PostgreSQL integration tests")

    # A fresh schema keeps both test runs and the application's feed independent.
    name = "test_feed_" + uuid4().hex
    with psycopg.connect(dsn, autocommit=True) as admin:
        schema = sql.Identifier(name)
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
        try:
            repository = Repository(make_conninfo(dsn, options=f"-csearch_path={name}"))
            repository.create_schema()
            yield repository
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema))


def created(comment_id=None):
    return {
        "comment_id": str(comment_id or uuid4()), "post_id": "main",
        "author_id": "reader", "author_name": "Капитан Диван", "source": "manual",
        "text": "Спасибо!", "created_at": "2026-12-05T10:00:00+00:00",
    }


def scored(event):
    return {
        **event, "status": "processed", "scored_at": "2026-12-05T10:00:01+00:00",
        "toxicity_score": 0.04, "is_toxic": False, "threshold": 0.5,
        "model_version": "initial", "chunk_count": 2, "chunk_scores": [0.02, 0.04],
        "inference_ms": 8.5,
    }


@pytest.mark.parametrize("result_first", [True, False])
def test_deliveries_preserve_one_scored_comment(repo, result_first):
    raw = created()
    result = scored(raw)
    failed = {**raw, "status": "error", "error_code": "inference_error"}

    if result_first:
        repo.save(result)
    else:
        repo.save(raw)
        pending = repo.comment(raw["comment_id"])
        assert pending["status"] == "pending" and pending["is_toxic"] is None

        repo.save(failed)
        assert repo.comment(raw["comment_id"])["status"] == "error"

    for delivery in [raw, result, result, failed, raw]:
        repo.save(delivery)

    repo.create_schema()
    assert repo.post()["comment_count"] == 1
    row = repo.comment(raw["comment_id"])
    assert row["status"] == "processed"
    assert row["chunk_scores"] == [0.02, 0.04]
    assert row["model_version"] == "initial" and row["is_toxic"] is False
    assert row["error_code"] is None


def test_keyset_uses_timestamp_and_id(repo):
    assert repo.comments() == []
    assert repo.post()["author_name"] == "readDonaldDump"
    oldest, middle, newest = (UUID(int=n) for n in (1, 2, 3))
    for comment_id in (oldest, middle, newest):
        repo.save(created(comment_id))

    first_page = repo.comments(limit=2)
    assert [row["comment_id"] for row in first_page] == [newest, middle]

    repo.save({**created(), "created_at": "2026-12-05T10:01:00+00:00"})
    second_page = repo.comments(limit=2, before=first_page[-1]["comment_id"])
    assert [row["comment_id"] for row in second_page] == [oldest]


def test_source_label_is_stored_but_not_in_public_feed(repo):
    event = {
        **created(), "source": "simulator", "dataset_revision": "revision",
        "dataset_split": "train", "dataset_row": 2, "true_label": 1,
    }
    repo.save(event)

    with repo.connect() as db:
        saved = db.execute("SELECT true_label, dataset_row FROM comments").fetchone()
    assert saved == {"true_label": 1, "dataset_row": 2}
    assert "true_label" not in repo.comments()[0]
    assert "true_label" not in repo.comment(event["comment_id"])


def test_old_comments_display_the_current_profile_name(repo):
    historical = {**created(), "author_id": "me", "author_name": "Капитан Диван"}
    simulated = {**created(), "source": "simulator", "author_name": "Капитан Диван"}
    for event in (historical, simulated):
        repo.save(event)

    assert repo.comment(historical["comment_id"])["author_name"] == "Админ"
    names = {str(row["comment_id"]): row["author_name"] for row in repo.comments()}
    assert names == {historical["comment_id"]: "Админ", simulated["comment_id"]: "Капитан Диван"}
