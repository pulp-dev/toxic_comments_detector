from uuid import uuid4
from unittest.mock import Mock
import json

import pytest
from fastapi.testclient import TestClient

from src.api import app as api
from src.bus import CREATED


@pytest.fixture
def client(monkeypatch):
    sender = Mock()
    monkeypatch.setattr(api, "producer", lambda: sender)
    return TestClient(api.app), sender


@pytest.mark.parametrize('text', ['   ', 'я' * 10_001, 'а\0б'])
def test_invalid_manual_text_is_rejected_before_kafka(client, text):
    http, sender = client
    response = http.post('/comments', json={'comment_id': str(uuid4()), 'text': text})
    assert response.status_code == 422
    sender.send.assert_not_called()


def test_manual_submission_keeps_id_and_profile(client):
    http, sender = client
    key = str(uuid4())
    text = 'э' * 10_000
    response = http.post('/comments', json={'comment_id': key, 'text': ' ' + text + ' '})
    assert response.status_code == 202
    topic, event = sender.send.call_args.args
    assert topic == CREATED
    assert (event['comment_id'], event['text'], event['source']) == (key, text, 'manual')
    assert event['author_name'] == 'Админ'


def test_failed_broker_delivery_is_retryable(client):
    http, sender = client
    sender.send.side_effect = BufferError('Queue full')
    response = http.post('/comments', json={'comment_id': str(uuid4()), 'text': 'Привет!'})
    assert response.status_code == 503
