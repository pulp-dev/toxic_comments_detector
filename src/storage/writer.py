import os

from src.bus import CREATED, SCORED, consume
from src.metrics import DB_RESULTS, ERRORS, WRITES, start_metrics_server
from src.storage.repository import Repository


def persist(repository, topic, event):
    try:
        with WRITES.time():
            changed = repository.save(event)
        DB_RESULTS.labels('changed' if changed else 'duplicate').inc()
    except Exception:
        ERRORS.labels('storage').inc()
        raise


def main():
    repository = Repository(os.environ['DATABASE_URL'])
    start_metrics_server()
    consume([CREATED, SCORED], 'persistence', lambda topic, event: persist(repository, topic, event))


if __name__ == '__main__':
    main()
