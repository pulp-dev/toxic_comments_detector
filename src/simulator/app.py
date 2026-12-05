import json
import logging
import os
import random
import time
from array import array
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from confluent_kafka import KafkaException

from src.assets import DATASET_REVISION
from src.bus import CREATED, Producer
from src.events import new_comment

ADJECTIVES = (
    'Ироничный', 'Сонный', 'Честный', 'Шумный', 'Важный', 'Спокойный',
    'Скромный', 'Учёный', 'Хитрый', 'Суровый', 'Вольный', 'Бодрый',
    'Жухлый', 'Темный', 'Вялый', 'Дряхлый', 'Мерзкий'
)
NOUNS = (
    'Пельмень', 'Барсук', 'Енот', 'Филин', 'Пингвин', 'Хомяк',
    'Кактус', 'Шмель', 'Карась', 'Суслик', 'Бублик', 'Крот',
)


class Dataset:
    """Keep one byte offset per line. Only the selected comment is decoded."""

    def __init__(self, directory: Path):
        self.parts = []
        self.size = 0
        for split in ("train", "test"):
            path = directory / f"{split}.jsonl"
            offsets = array('Q')
            position = 0
            with path.open('rb') as file:
                for line in file:
                    if line.strip():
                        offsets.append(position)
                    position += len(line)
            self.parts.append((split, path, offsets))
            self.size += len(offsets)

        if not self.size:
            raise ValueError("Датасет пуст")

    def random_event(self) -> dict:
        index = random.randrange(self.size)
        for split, path, offsets in self.parts:
            if index < len(offsets):
                break
            index -= len(offsets)

        with path.open('rb') as file:
            file.seek(offsets[index])
            row = json.loads(file.readline())

        name = f"{random.choice(ADJECTIVES)} {random.choice(NOUNS)}"
        author_id = str(uuid5(NAMESPACE_URL, 'comment-feed/' + name))
        event = new_comment(row['text'], author_id, name, 'simulator')
        event.update(
            dataset_revision=DATASET_REVISION,
            dataset_split=split,
            dataset_row=index,
            true_label=row['label'],
        )
        return event


def main():
    low = float(os.getenv('SIMULATOR_MIN_DELAY_SECONDS', 5))
    high = float(os.getenv('SIMULATOR_MAX_DELAY_SECONDS', 8))
    if not 0 < low <= high:
        raise ValueError('Expected 0 < SIMULATOR_MIN_DELAY_SECONDS <= SIMULATOR_MAX_DELAY_SECONDS')

    dataset = Dataset(Path(os.getenv('DATASET_DIR', 'dataset')))
    producer = Producer()
    while True:
        time.sleep(random.uniform(low, high))
        event = dataset.random_event()
        while True:
            try:
                producer.send(CREATED, event)
                break
            except (KafkaException, BufferError):
                logging.warning('Retrying comment %s after Kafka delivery failure', event['comment_id'])
                time.sleep(2)


if __name__ == '__main__':
    main()
