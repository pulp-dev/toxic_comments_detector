import os

from src.bus import CREATED, SCORED, consume
from src.storage.repository import Repository


def main():
    repository = Repository(os.environ["DATABASE_URL"])

    def persist(topic: str, event: dict):
        repository.save(event)

    consume([CREATED, SCORED], "persistence", persist)


if __name__ == "__main__":
    main()
