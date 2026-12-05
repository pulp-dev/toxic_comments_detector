"""Small Kafka transports. A handler finishes its work before its offset is committed."""

import json
import os
from collections.abc import Callable

from confluent_kafka import Consumer, KafkaError, KafkaException, Producer as KafkaProducer
from confluent_kafka.admin import AdminClient, NewTopic

CREATED = "comments.created"
SCORED = "comments.scored"
DLQ = "comments.dlq"
COMMENT_FIELDS = {"comment_id", "text", "source", "post_id", "author_id", "author_name", "created_at"}


def broker_config() -> dict:
    return {"bootstrap.servers": os.getenv("KAFKA_BROKERS", "kafka:9092")}


def create_topics():
    admin = AdminClient(broker_config())
    topics = [NewTopic(name, num_partitions=1, replication_factor=1) for name in (CREATED, SCORED, DLQ)]
    for future in admin.create_topics(topics).values():
        try:
            future.result()
        except KafkaException as exc:
            if exc.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise


class Producer:
    def __init__(self):
        self.client = KafkaProducer({
            **broker_config(),
            "enable.idempotence": True,
            "message.timeout.ms": 6000,
        })

    def ping(self):
        self.client.list_topics(timeout=2)

    def send(self, topic: str, event: dict):
        delivered = []

        def acknowledge(error, message):
            delivered.append(error)

        data = json.dumps(event, ensure_ascii=False).encode()
        self.client.produce(topic, data, key=event.get("comment_id"), on_delivery=acknowledge)
        while not delivered:
            self.client.poll(0.05)
        if delivered[0] is not None:
            raise KafkaException(delivered[0])


def consume(topics: list[str], group: str, handler: Callable[[str, dict], None]):
    consumer = Consumer({
        **broker_config(),
        "group.id": group,
        "auto.offset.reset": "earliest",
        "session.timeout.ms": 10000,
        "enable.auto.commit": False,
    })
    consumer.subscribe(topics)
    try:
        while True:
            message = consumer.poll(1)
            if message is None:
                continue
            if message.error():
                raise KafkaException(message.error())

            try:
                event = json.loads(message.value())
                if not isinstance(event, dict) or not COMMENT_FIELDS.issubset(event):
                    raise ValueError("Incomplete comment event")
            except (ValueError, TypeError) as exc:
                Producer().send(DLQ, {"topic": message.topic(), "offset": message.offset(), "error": str(exc)})
            else:
                handler(message.topic(), event)

            consumer.commit(message=message, asynchronous=False)
    finally:
        consumer.close()
