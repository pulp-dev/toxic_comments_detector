import math

from src.training.progress import Progress


def compute_metrics(labels, scores, threshold=0.5):
    from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, log_loss, precision_score, recall_score, roc_auc_score

    if not labels or len(labels) != len(scores) or not all(math.isfinite(score) and 0 <= score <= 1 for score in scores):
        raise ValueError('Неверные результаты оценки')
    predicted = [int(score >= threshold) for score in scores]
    both_classes = len(set(labels)) == 2
    return dict(count=len(labels), loss=float(log_loss(labels, scores, labels=[0, 1])),
                f1=float(f1_score(labels, predicted, zero_division=0)),
                precision=float(precision_score(labels, predicted, zero_division=0)),
                recall=float(recall_score(labels, predicted, zero_division=0)),
                roc_auc=float(roc_auc_score(labels, scores)) if both_classes else None,
                pr_auc=float(average_precision_score(labels, scores)) if both_classes else None,
                confusion_matrix=confusion_matrix(labels, predicted, labels=[0, 1]).tolist())


def evaluate_model(model, rows):
    model.model.eval()
    scores = []
    progress = Progress('Валидация', len(rows))
    for index, row in enumerate(rows, 1):
        scores.append(model.score(row['text'])['toxicity_score'])
        progress.update(index)
    return compute_metrics([row['label'] for row in rows], scores, model.threshold)


def evaluate_features(model, rows):
    import torch

    model.model.eval()
    scores = []
    progress = Progress('Валидация', len(rows))
    with torch.no_grad():
        for start in range(0, len(rows), 128):
            batch = rows[start:start + 128]
            lengths = [len(row['features']) for row in batch]
            features = torch.cat([row['features'] for row in batch])
            probabilities = model.model.classifier(features).softmax(dim=-1)[:, model.toxic_class]
            scores.extend(part.max().item() for part in probabilities.split(lengths))
            progress.update(start + len(batch))
    metrics = compute_metrics([row['label'] for row in rows], scores, model.threshold)
    metrics.update(scope='fixed', threshold=model.threshold)
    return metrics


def decide_promotion(candidate, baseline, config):
    for metrics in (candidate, baseline):
        if any(metrics.get(key) is None or not math.isfinite(metrics[key]) for key in ('f1', 'recall', 'roc_auc', 'pr_auc', 'loss')):
            return False, 'Недостаточно данных для оценки'
    if candidate['f1'] < baseline['f1'] - config.max_f1_drop:
        return False, 'Снизился F1'
    if candidate['recall'] < baseline['recall'] - config.max_recall_drop:
        return False, 'Снизилась полнота'
    if candidate['f1'] <= baseline['f1'] and candidate['loss'] >= baseline['loss']:
        return False, 'Нет улучшения'
    return True, 'Качество подтверждено'
