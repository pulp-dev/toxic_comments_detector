import os
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    epochs: int = 1
    batch_size: int = 64
    learning_rate: float = 0.00002
    min_new_examples: int = 16
    protocol: int = 3
    max_train_examples: int = 5000
    max_f1_drop: float = 0.0
    max_recall_drop: float = 0.0

    @classmethod
    def from_environment(cls):
        values = {}
        for name, field in cls.__dataclass_fields__.items():
            values[name] = type(field.default)(os.getenv('TRAINING_' + name.upper(), field.default))
        result = cls(**values)
        if result.epochs < 1 or result.batch_size < 1 or result.learning_rate <= 0 or result.min_new_examples < 1:
            raise ValueError('Неверные параметры обучения')
        if not 0 <= result.max_f1_drop <= 1 or not 0 <= result.max_recall_drop <= 1:
            raise ValueError('Неверные допуски качества')
        if result.protocol != 3 or not 2 <= result.max_train_examples <= 5000:
            raise ValueError('Неверный размер снимка')
        if result.min_new_examples > result.max_train_examples:
            raise ValueError('Неверное число новых примеров')
        return result

    def to_dict(self):
        return asdict(self)
