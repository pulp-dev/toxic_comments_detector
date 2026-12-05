import hashlib
import json
from unittest.mock import Mock

import pytest

from src.assets import INITIAL_MODEL, ModelRegistry


def staged_bundle(root, version, weights):
    bundle = root / f"stage-{version}"
    bundle.mkdir()
    artifacts = {
        "model.safetensors": weights,
        "config.json": b'{"max_position_embeddings": 2048}',
        "vocab.txt": b"[PAD]\n[UNK]\n",
        "tokenizer_config.json": b"{}",
        "special_tokens_map.json": b"{}",
    }
    manifest = {**INITIAL_MODEL, "version": version, "files": {}}
    for name, content in artifacts.items():
        (bundle / name).write_bytes(content)
        manifest["files"][name] = hashlib.sha256(content).hexdigest()
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    return bundle


def test_registry_only_serves_published_versions(tmp_path):
    registry = ModelRegistry(tmp_path)
    registry.publish(staged_bundle(tmp_path, "first", b"old"))
    new = staged_bundle(tmp_path, "second", b"new")
    assert registry.latest()[1]["version"] == "first"

    registry.publish(new)
    registry.bootstrap()
    directory, manifest = registry.latest()
    assert manifest["version"] == "second"
    assert (directory / "model.safetensors").read_bytes() == b"new"
    assert (registry.versions / "first" / "model.safetensors").read_bytes() == b"old"


def test_registry_checks_integrity_before_publish_and_load(tmp_path):
    registry = ModelRegistry(tmp_path)
    registry.publish(staged_bundle(tmp_path, "first", b"old"))
    candidate = staged_bundle(tmp_path, "second", b"new")
    (candidate / "model.safetensors").write_bytes(b"incomplete")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        registry.publish(candidate)
    assert registry.latest()[1]["version"] == "first"

    (registry.versions / "first" / "model.safetensors").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        registry.latest()


@pytest.mark.parametrize("bad_field,value", [
    ("files", {}),
    ("vocab.txt", None),
    ("threshold", None),
    ("threshold", 1.1),
    ("toxic_class", 2),
    ("max_length", 3000),
    ("overlap", 510),
])
def test_invalid_candidate_keeps_previous_version(tmp_path, bad_field, value):
    registry = ModelRegistry(tmp_path)
    registry.publish(staged_bundle(tmp_path, "first", b"old"))
    candidate = staged_bundle(tmp_path, "second", b"new")
    path = candidate / "manifest.json"
    manifest = json.loads(path.read_text())
    if bad_field == "vocab.txt":
        (candidate / bad_field).unlink()
        del manifest["files"][bad_field]
    elif value is None:
        del manifest[bad_field]
    else:
        manifest[bad_field] = value
    path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError):
        registry.publish(candidate)
    assert registry.latest()[1]["version"] == "first"
    assert not (registry.versions / "second").exists()


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    # Exercise the pinned demo model even if the local deployment has a newer version.
    baseline = ModelRegistry().versions / "initial"
    if not (baseline / "model.safetensors").is_file():
        pytest.skip("Run python -m src.assets to download the baseline for the ML smoke tests")

    import torch
    from src.worker.model import ToxicityModel

    registry = ModelRegistry(tmp_path_factory.mktemp("model-registry"))
    registry.versions.mkdir()
    (registry.versions / "initial").symlink_to(baseline.resolve(), target_is_directory=True)
    registry.pointer.write_text("initial\n")

    torch.set_num_threads(2)
    return ToxicityModel(registry)


def test_short_real_predictions(model):
    neutral = model.score("Прекрасный солнечный день!")
    toxic = model.score("Какой же ты тупой идиот, придурок!")
    assert neutral["model_version"] == toxic["model_version"] == "initial"
    assert neutral["is_toxic"] is False
    assert toxic["is_toxic"] is True
    assert toxic["chunk_count"] == 1
    assert toxic["toxicity_score"] == toxic["chunk_scores"][0]


def test_long_comment_preserves_boundaries_and_tail(model):
    text = ("Солнце, небо, облака, трава. " * 220) + "А вот и конец."
    expected = model.tokenizer(text, add_special_tokens=False)["input_ids"]
    encoded = model.tokenize(text)
    windows = []
    for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"]):
        windows.append(ids[mask.bool()].tolist()[1:-1])  # Exclude CLS and SEP.

    assert len(windows) > 1
    assert len(windows[0]) == 510
    reconstructed = windows[0].copy()
    for previous, current in zip(windows, windows[1:]):
        assert previous[-128:] == current[:128]
        reconstructed.extend(current[128:])
    assert reconstructed == expected

    result = model.score(text)
    assert result["chunk_count"] == len(result["chunk_scores"]) == len(windows)
    assert result["toxicity_score"] == max(result["chunk_scores"])
    assert result["is_toxic"] == (result["toxicity_score"] >= 0.5)


def test_worker_passes_only_text_and_keeps_source_metadata(model):
    from src.bus import CREATED, SCORED
    from src.worker.__main__ import ModerationWorker

    # Deliberately wrong dataset label: the result must still come from the model.
    original = {"comment_id": "one", "text": "Какой же ты тупой идиот, придурок!", "true_label": 0}
    producer = Mock()
    worker = ModerationWorker(model, producer)
    worker.process(CREATED, original)

    topic, delivered = producer.send.call_args.args
    assert topic == SCORED
    assert delivered["status"] == "processed" and delivered["is_toxic"] is True
    assert delivered["true_label"] == 0 and delivered["text"] == original["text"]
    assert delivered["model_version"] == model.version


def test_worker_distinguishes_inference_and_delivery_errors():
    from src.bus import CREATED
    from src.worker.__main__ import ModerationWorker

    model = Mock(version="broken")
    model.score.side_effect = RuntimeError("inference failed")
    producer = Mock()
    worker = ModerationWorker(model, producer)
    original = {"comment_id": "one", "text": "Добрый день"}
    worker.process(CREATED, original)

    result = producer.send.call_args.args[1]
    assert result["status"] == "error" and result["error_code"] == "RuntimeError"
    assert result.get("is_toxic") is None

    producer.send.side_effect = ConnectionError("broker offline")
    with pytest.raises(ConnectionError, match="broker offline"):
        worker.process(CREATED, original)
