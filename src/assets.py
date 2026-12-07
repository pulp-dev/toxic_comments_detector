"""Pinned demo assets and the on-disk format shared by bootstrap and the worker."""

import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen


INITIAL_MODEL = {
    "version": "initial",
    "source": "khvatov/ru_toxicity_detector",
    "revision": "388ba5492f0c8761a5955ca500d07c730b278c01",
    "toxic_class": 1,
    "threshold": 0.5,
    "max_length": 512,
    "overlap": 128,
    "files": {
        "config.json": "5782f4a2ad86c0063ea3512c97c800051f17652cad9e7790c56c8a2fb22a2aec",
        "model.safetensors": "10d882beddec1c14f731ecdab9f777b0ae1bb0397387eae3766ce3d45359100a",
        "vocab.txt": "f056a69b097422652053bf87565c35543e5d81540ca4b7dddd28de4157a969e0",
        "tokenizer_config.json": "9c18093a44ed9279a418ec9e1ff6c9c059a7008e883b4325b6cf20c49cd732ea",
        "special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    },
}
DATASET_ID = "AlexSham/Toxic_Russian_Comments"
DATASET_REVISION = "a72ec0ab553d92d14a48bef0c0f4927c950bcf4c"
DATASET_FILES = {
    "train.jsonl": "ac227950c8020320a6ca016ad7f178003082dea99caa463aa74f4f4e6fa2ba16",
    "test.jsonl": "5ea5d3382e19377af885f87f56c614536016ec9f0f70b2394b30e4062e4eb95a",
}


def check_file(path: Path, expected_digest: str) -> None:
    with path.open("rb") as stream:
        actual_digest = hashlib.file_digest(stream, "sha256").hexdigest()

    if actual_digest != expected_digest:
        raise ValueError(f"SHA-256 mismatch for {path}")


def download(url: str, path: Path, digest: str) -> None:
    logging.info("Downloading %s", path.name)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            with urlopen(url, timeout=120) as response:
                shutil.copyfileobj(response, output, length=1024 * 1024)
            output.flush()
            check_file(temporary, digest)
            temporary.chmod(0o644)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def check_inference_settings(manifest: dict, context_length: int) -> None:
    toxic_class = manifest["toxic_class"]
    threshold = manifest["threshold"]
    if type(toxic_class) is not int or toxic_class not in (0, 1):
        raise ValueError("toxic_class must identify one of the two output classes")
    if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between zero and one")

    window = manifest["max_length"]
    overlap = manifest["overlap"]
    if type(window) is not int or not 3 <= window <= context_length:
        raise ValueError("max_length must fit the model's context window")
    if type(overlap) is not int or not 0 <= overlap < window - 2:
        raise ValueError("overlap must be smaller than the number of content tokens")


class ModelRegistry:
    def __init__(self, root: Path | None = None):
        self.database_url = os.getenv("REGISTRY_DATABASE_URL") if root is None else None
        self.root = root or Path(os.getenv("MODEL_REGISTRY_DIR", "model_registry"))
        self.versions = self.root / "versions"
        self.pointer = self.root / "latest.txt"

    @staticmethod
    def _inspect(directory: Path) -> dict:
        manifest = json.loads((directory / "manifest.json").read_text())
        missing = INITIAL_MODEL.keys() - manifest.keys()
        if missing:
            raise ValueError(f"Missing manifest fields: {sorted(missing)}")

        files = manifest["files"]
        missing = INITIAL_MODEL["files"].keys() - files.keys()
        if missing:
            raise ValueError(f"Missing classifier files: {sorted(missing)}")

        contents = {p.name for p in directory.iterdir() if p.is_file() and p.name != "manifest.json"}
        if set(files) != contents:
            raise ValueError(f"Model files differ from the manifest in {directory}")
        for filename, digest in files.items():
            path = directory / filename
            if path.stat().st_size == 0:
                raise ValueError(f"Empty classifier file: {filename}")
            check_file(path, digest)

        config = json.loads((directory / "config.json").read_text())
        check_inference_settings(manifest, config["max_position_embeddings"])
        return manifest

    def _directory(self, version: str) -> Path:
        if not version or version.startswith(".") or Path(version).name != version:
            raise ValueError(f"Invalid model version: {version}")
        return self.versions / version

    def latest_version(self) -> str:
        if self.database_url:
            from src.training.registry_repository import RegistryRepository
            return RegistryRepository(self.database_url).selected_version()
        return self.pointer.read_text().strip()

    def latest(self) -> tuple[Path, dict]:
        return self.get_version(self.latest_version())

    def get_version(self, version):
        directory = self._directory(version)
        manifest = self._inspect(directory)
        if manifest["version"] != version:
            raise ValueError(f"Manifest version differs from {version}")
        return directory, manifest

    def publish(self, staged: Path) -> None:
        """Publish a complete directory on the same filesystem after quality checks."""
        manifest = self._inspect(staged)
        version = manifest["version"]
        self.versions.mkdir(parents=True, exist_ok=True)
        staged.rename(self._directory(version))
        self._point_to(version)

    def _point_to(self, version: str) -> None:
        with tempfile.NamedTemporaryFile(mode="w", dir=self.root, delete=False) as pointer:
            pointer.write(version + "\n")
        temporary = Path(pointer.name)
        temporary.chmod(0o644)
        temporary.replace(self.pointer)

    def bootstrap(self) -> None:
        if self.pointer.exists():
            return

        self.versions.mkdir(parents=True, exist_ok=True)
        initial = self.versions / "initial"
        if initial.is_dir():
            # A previous publication may have finished just before writing latest.txt.
            if self._inspect(initial) != INITIAL_MODEL:
                raise ValueError("Unexpected initial model manifest")
            self._point_to("initial")
            return

        with tempfile.TemporaryDirectory(dir=self.root) as temporary:
            staged = Path(temporary) / "bundle"
            staged.mkdir()
            base = f"https://huggingface.co/{INITIAL_MODEL['source']}/resolve/{INITIAL_MODEL['revision']}"
            for name, digest in INITIAL_MODEL["files"].items():
                download(f"{base}/{name}", staged / name, digest)

            (staged / "manifest.json").write_text(json.dumps(INITIAL_MODEL, indent=2) + "\n")
            self.publish(staged)


def prepare_assets() -> None:
    ModelRegistry().bootstrap()

    directory = Path(os.getenv("DATASET_DIR", "dataset"))
    directory.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{DATASET_REVISION}"
    for name, digest in DATASET_FILES.items():
        path = directory / name
        if path.exists():
            check_file(path, digest)
        else:
            download(f"{base}/{name}", path, digest)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    prepare_assets()
