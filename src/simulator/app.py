import logging
import os
import random
import time

from confluent_kafka import KafkaException

from src.bus import CREATED, Producer
from src.training.data_repository import from_environment


def main():
    low = float(os.getenv('SIMULATOR_MIN_DELAY_SECONDS', 5))
    high = float(os.getenv('SIMULATOR_MAX_DELAY_SECONDS', 8))
    if not 0 < low <= high:
        raise ValueError('Expected 0 < SIMULATOR_MIN_DELAY_SECONDS <= SIMULATOR_MAX_DELAY_SECONDS')

    repository = from_environment()
    producer = Producer()
    with repository.connect() as lock:
        if not lock.execute('SELECT pg_try_advisory_lock(731902) AS acquired').fetchone()['acquired']:
            raise RuntimeError('Симулятор уже запущен')
        while True:
            event = repository.get_or_create_pending_event()
            if event is None:
                logging.info('Резерв исчерпан')
                time.sleep(30)
                continue
            time.sleep(random.uniform(low, high))
            while True:
                try:
                    producer.send(CREATED, event)
                    repository.mark_delivered(event)
                    break
                except (KafkaException, BufferError):
                    logging.warning('Повтор отправки %s', event['comment_id'])
                    time.sleep(2)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
