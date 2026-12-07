import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock, Thread

import torch

from src.assets import ModelRegistry
from src.metrics import INFERENCE, DELIVERY, RESULTS, ERRORS, SCORES, LAST_SUCCESS, record_model_switch, start_metrics_server
from src.bus import CREATED, SCORED, Producer, consume
from src.worker.model import ToxicityModel


class ModerationWorker:
    def __init__(self, model: ToxicityModel, producer: Producer):
        self.model = model
        self.producer = producer
        self._model_lock = Lock()

    def _reload_if_changed(self, registry: ModelRegistry) -> None:
        active = self.model
        published = registry.latest_version()
        if published == active.version:
            return

        logging.info("Detected model %s, loading in the background", published)
        candidate = ToxicityModel(registry)  # Includes checksum verification and warm-up.
        if candidate.version != registry.latest_version():
            logging.info("Skipping superseded model %s", candidate.version)
            return

        with self._model_lock:
            self.model = candidate
        record_model_switch()
        if registry.database_url:
            from src.training.registry_repository import RegistryRepository
            RegistryRepository(registry.database_url).record_activation(candidate.version)
        logging.info("Switched model from %s to %s", active.version, candidate.version)

    @contextmanager
    def watch_registry(self, registry: ModelRegistry, poll_seconds: float = 5):
        stopped = Event()

        def watch():
            while not stopped.wait(poll_seconds):
                try:
                    self._reload_if_changed(registry)
                except Exception:
                    ERRORS.labels("reload").inc()
                    logging.exception("Model reload failed, still serving %s", self.model.version)

        watcher = Thread(target=watch, name="model-reloader")
        watcher.start()
        try:
            yield
        finally:
            stopped.set()
            watcher.join()

    def process(self, topic: str, event: dict) -> None:
        with self._model_lock:
            model = self.model

        try:
            with INFERENCE.time():
                result = {"status": "processed", **model.score(event["text"])}
        except (ValueError, RuntimeError) as error:
            ERRORS.labels("inference").inc()
            logging.exception("Inference failed for comment %s", event["comment_id"])
            result = {
                "status": "error",
                "model_version": model.version,
                "error_code": type(error).__name__,
            }

        try:
            with DELIVERY.time():
                self.producer.send(SCORED, {
                    **event,
                    **result,
                    "scored_at": datetime.now(timezone.utc).isoformat(),
                })
        except Exception:
            ERRORS.labels("delivery").inc()
            raise
        RESULTS.labels(result["status"]).inc()
        if "toxicity_score" in result:
            SCORES.observe(result["toxicity_score"])
        LAST_SUCCESS.set_to_current_time()
        logging.info("%s comment=%s model=%s", result["status"], event["comment_id"], model.version)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    ready = Path("/tmp/worker-ready")
    ready.unlink(missing_ok=True)

    start_metrics_server()
    torch.set_num_threads(2)
    registry = ModelRegistry()
    worker = ModerationWorker(ToxicityModel(registry), Producer())
    logging.info("Loaded model %s", worker.model.version)
    if registry.database_url:
        from src.training.registry_repository import RegistryRepository
        RegistryRepository(registry.database_url).record_activation(worker.model.version)
    ready.touch()
    try:
        with worker.watch_registry(registry):
            consume([CREATED], "moderation", worker.process)
    finally:
        ready.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
