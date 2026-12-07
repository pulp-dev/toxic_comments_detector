"""Load one immutable model bundle and score entire comments with it."""

import math
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.assets import ModelRegistry


class ToxicityModel:
    def __init__(self, registry: ModelRegistry, version=None, bundle=None):
        directory, manifest = bundle or (registry.get_version(version) if version else registry.latest())
        self.version = manifest["version"]
        self.threshold = manifest["threshold"]
        self.toxic_class = manifest["toxic_class"]
        self.max_length = manifest["max_length"]
        self.overlap = manifest["overlap"]

        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            directory, local_files_only=True, use_safetensors=True
        ).eval()
        self.score("Проверка модели")

    def tokenize(self, text: str):
        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            stride=self.overlap,
            truncation=True,
            padding=True,
            return_overflowing_tokens=True,
            return_tensors="pt",
        )
        del encoded["overflow_to_sample_mapping"]
        return encoded

    @torch.inference_mode()
    def score(self, text: str) -> dict:
        started = time.perf_counter()
        chunks = self.tokenize(text)
        chunk_count = len(chunks["input_ids"])

        scores = []
        for start in range(0, chunk_count, 4):
            batch = {name: tensor[start : start + 4] for name, tensor in chunks.items()}
            logits = self.model(**batch).logits
            scores.extend(logits.softmax(dim=-1)[:, self.toxic_class].tolist())

        if not all(math.isfinite(score) for score in scores):
            raise ValueError("Non-finite model output")

        maximum = max(scores)
        return {
            "toxicity_score": maximum,
            "is_toxic": maximum >= self.threshold,
            "threshold": self.threshold,
            "model_version": self.version,
            "chunk_count": chunk_count,
            "chunk_scores": scores,
            "inference_ms": round((time.perf_counter() - started) * 1000, 2),
        }
