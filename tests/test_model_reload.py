import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import pytest
import torch

from src.assets import ModelRegistry
from src.bus import CREATED
from src.worker import __main__ as worker_module
from src.worker.model import ToxicityModel


def wait_for_version(worker, version):
    deadline = time.monotonic() + 10
    while worker.model.version != version:
        assert time.monotonic() < deadline, f"Worker did not activate {version}"
        time.sleep(.01)


def test_reload_serves_comments_during_warmup_and_keeps_inflight_version(tmp_path, monkeypatch):
    baseline = (ModelRegistry().versions / "initial").resolve()
    if not (baseline / "model.safetensors").is_file():
        pytest.skip("Baseline model required for the live reload test")

    registry = ModelRegistry(tmp_path)
    registry.versions.mkdir()
    (registry.versions / "initial").symlink_to(baseline, target_is_directory=True)
    registry.pointer.write_text("initial\n")
    torch.set_num_threads(2)
    producer = Mock()
    worker = worker_module.ModerationWorker(ToxicityModel(registry), producer)

    # Publish the real weights with a new threshold, entirely in the test registry.
    stage = tmp_path / "stage"
    stage.mkdir()
    manifest = json.loads((baseline / "manifest.json").read_text())
    manifest.update(version="v2", threshold=0.0)
    for name in manifest["files"]:
        (stage / name).symlink_to(baseline / name)
    (stage / "manifest.json").write_text(json.dumps(manifest))

    warming, finish_warmup = Event(), Event()
    scoring, finish_comment = Event(), Event()
    real_score = ToxicityModel.score

    def controlled_score(model, text):
        if model.version == "v2" and text == "Проверка модели":
            warming.set()
            assert finish_warmup.wait(15)
        if text == "Комментарий в обработке":
            scoring.set()
            assert finish_comment.wait(15)
        return real_score(model, text)

    monkeypatch.setattr(ToxicityModel, "score", controlled_score)
    neutral = "Прекрасный солнечный день!"

    def send(key, text):
        worker.process(CREATED, {"comment_id": key, "text": text})

    with ThreadPoolExecutor(max_workers=1) as consumer, worker.watch_registry(registry, .02):
        try:
            registry.publish(stage)
            assert warming.wait(20)
            consumer.submit(send, "during", neutral).result(timeout=5)
            inflight = consumer.submit(send, "inflight", "Комментарий в обработке")
            assert scoring.wait(5)
            finish_warmup.set()
            wait_for_version(worker, "v2")
        finally:
            finish_warmup.set()
            finish_comment.set()

        inflight.result(timeout=5)
        send("after", neutral)

    results = [call.args[1] for call in producer.send.call_args_list]
    assert [(r["comment_id"], r["model_version"]) for r in results] == [
        ("during", "initial"), ("inflight", "initial"), ("after", "v2"),
    ]
    assert results[0]["is_toxic"] is False
    assert results[2]["is_toxic"] is True and results[2]["threshold"] == 0.0


def test_failed_reload_keeps_serving_and_watches_for_next_publication(tmp_path, monkeypatch, caplog):
    registry = ModelRegistry(tmp_path)
    registry.pointer.write_text("broken\n")
    attempted = Event()

    def load(registry):
        version = registry.latest_version()
        if version == "broken":
            attempted.set()
            raise RuntimeError("Warm-up failed")
        return Mock(version=version)

    monkeypatch.setattr(worker_module, "ToxicityModel", load)
    old = Mock(version="old")
    old.score.return_value = {"model_version": "old"}
    producer = Mock()
    worker = worker_module.ModerationWorker(old, producer)
    with worker.watch_registry(registry, .02):
        assert attempted.wait(5)
        worker.process(CREATED, {"comment_id": "1", "text": "Пока работает старая"})
        assert producer.send.call_args.args[1]["model_version"] == "old"
        registry._point_to("fixed")
        wait_for_version(worker, "fixed")
    assert "Warm-up failed" in caplog.text


def test_unchanged_and_superseded_versions(tmp_path, monkeypatch):
    registry = ModelRegistry(tmp_path)
    registry.pointer.write_text("v1\n")
    worker = worker_module.ModerationWorker(Mock(version="v1"), Mock())

    def load(registry):
        version = registry.latest_version()
        if version == "v2":
            registry._point_to("v3")
        return Mock(version=version)

    loader = Mock(side_effect=load)
    monkeypatch.setattr(worker_module, "ToxicityModel", loader)
    worker._reload_if_changed(registry)
    loader.assert_not_called()

    registry._point_to("v2")
    worker._reload_if_changed(registry)
    assert worker.model.version == "v1"
    worker._reload_if_changed(registry)
    assert worker.model.version == "v3"
