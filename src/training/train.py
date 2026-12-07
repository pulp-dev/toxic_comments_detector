import hashlib
import json
import random
from pathlib import Path

from src.training.evaluate import evaluate_features
from src.training.progress import Progress


def load_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream]


def build_feature_rows(model, rows):
    import torch

    result = []
    progress = Progress('Подготовка текстов', len(rows))
    model.model.eval()
    with torch.no_grad():
        for index, row in enumerate(rows, 1):
            encoded = model.tokenize(row['text'])
            features = []
            for start in range(0, len(encoded['input_ids']), 4):
                batch = {name: value[start:start + 4] for name, value in encoded.items()}
                features.append(model.model.bert(**batch).pooler_output.detach())
            result.append({**row, 'example_id': row.get('example_id', hashlib.sha256(row['text'].encode()).hexdigest()),
                           'features': torch.cat(features)})
            progress.update(index)
    return result


def freeze_encoder(network):
    network.requires_grad_(False)
    for parameter in network.parameters():
        parameter.grad = None
    network.classifier.requires_grad_(True)
    network.eval()
    network.classifier.train()
    return list(network.classifier.parameters())


def train_candidate(model, rows, validation, config, record_epoch, prepared=False):
    import torch

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    trainable = freeze_encoder(model.model)
    if not prepared:
        rows = build_feature_rows(model, rows)
        validation = build_feature_rows(model, validation)
    if {row['label'] for row in rows} != {0, 1}:
        raise ValueError('В снимке нужны оба класса')
    dataset = rows
    example_ids = [row['example_id'] for row in rows]

    def collator(batch):
        features = torch.cat([row['features'] for row in batch])
        lengths = [len(row['features']) for row in batch]
        labels = torch.tensor([model.toxic_class if row['label'] else 1 - model.toxic_class for row in batch])
        return features, lengths, labels

    generator = torch.Generator().manual_seed(config.seed)
    loader = torch.utils.data.DataLoader(dataset, batch_size=config.batch_size, shuffle=True,
                                         generator=generator, collate_fn=collator)
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate)
    for epoch in range(1, config.epochs + 1):
        model.model.eval()
        model.model.classifier.train()
        total_loss, count = 0.0, 0
        progress = Progress(f'Эпоха {epoch}/{config.epochs}', len(loader))
        for step, batch in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            features, lengths, labels = batch
            logits = model.model.classifier(features)
            selected = [part[part.softmax(dim=-1)[:, model.toxic_class].argmax()] for part in logits.split(lengths)]
            loss = torch.nn.functional.cross_entropy(torch.stack(selected), labels)
            size = len(labels)
            if not torch.isfinite(loss):
                raise ValueError('Нечисловая ошибка обучения')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            total_loss += loss.item() * size
            count += size
            progress.update(step)
        metrics = evaluate_features(model, validation)
        record_epoch(epoch, dict(train_loss=total_loss / count, validation_loss=metrics['loss'],
                                 f1=metrics['f1'], recall=metrics['recall'],
                                 trained_count=count, excluded_long=0))
    metrics['trained_example_ids'] = example_ids
    return metrics


def save_candidate_bundle(model, manifest, directory, version, parent):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.model.save_pretrained(directory, safe_serialization=True)
    model.tokenizer.save_pretrained(directory)
    files = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.name != 'manifest.json':
            with path.open('rb') as stream:
                files[path.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    manifest = {**manifest, 'version': version, 'parent_version': parent, 'files': files, 'training_mode': 'classifier_only', 'training_protocol': 3}
    (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest
