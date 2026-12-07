import hashlib
import json
import random
import unicodedata
from pathlib import Path

from src.assets import DATASET_REVISION


def text_fingerprint(text):
    normalized = ' '.join(unicodedata.normalize('NFKC', text).casefold().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def prepare_partitions(directory, seed=42, validation_fraction=0.1):
    if not 0 < validation_fraction < 1:
        raise ValueError('Неверные доли выборок')
    groups = {}
    for split in ('test', 'train'):
        with (Path(directory) / f'{split}.jsonl').open() as stream:
            for index, line in enumerate(stream):
                row = json.loads(line)
                text, label = row['text'].strip(), row['label']
                if not text or label not in (0, 1):
                    raise ValueError('Неверный обучающий пример')
                key = text_fingerprint(text)
                if key in groups:
                    old = groups[key]
                    if old['label'] != label:
                        old['conflict'] = True
                    continue
                groups[key] = dict(example_id=key, text=text, label=int(label),
                                   dataset_split=split, dataset_row=index, conflict=False)
    conflicts = sum(row['conflict'] for row in groups.values())
    rows = [{key: value for key, value in row.items() if key != 'conflict'} for row in groups.values() if not row['conflict']]
    training = [row for row in rows if row['dataset_split'] == 'train']
    rng = random.Random(seed)
    for label in (0, 1):
        subset = [row for row in training if row['label'] == label]
        rng.shuffle(subset)
        validation_end = max(1, int(len(subset) * validation_fraction))
        for i, row in enumerate(subset):
            row['partition'] = 'validation' if i < validation_end else 'reserve'
    for row in rows:
        if row['dataset_split'] == 'test':
            row['partition'] = 'test'
    rng.shuffle(rows)
    validate_partitions(rows)
    payload = json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()
    manifest = dict(revision=DATASET_REVISION, seed=seed, validation_fraction=validation_fraction,
                    protocol=2, checksum=hashlib.sha256(payload).hexdigest(),
                    excluded_conflicts=conflicts)
    return rows, manifest


def validate_partitions(rows):
    keys = [row['example_id'] for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Выборки пересекаются')
    for partition in ('reserve', 'validation', 'test'):
        if {row['label'] for row in rows if row['partition'] == partition} != {0, 1}:
            raise ValueError(f'В выборке {partition} нужны оба класса')
