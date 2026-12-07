import hashlib
import logging
import os
from pathlib import Path
from uuid import uuid4

from src.assets import ModelRegistry
from src.training.config import TrainingConfig
from src.training.data_repository import from_environment as data_repository
from src.training.evaluate import evaluate_features
from src.training.publish import publish_candidate, register_candidate
from src.training.registry_repository import from_environment as registry_repository
from src.training.train import build_feature_rows, load_rows, save_candidate_bundle, train_candidate


def verify_snapshot(snapshot):
    for name in ('train', 'validation'):
        item = snapshot[name]
        with Path(item['path']).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != item['sha256']:
                raise ValueError('Снимок данных изменён')


def run_training_pipeline(run_id=None):
    import torch
    from src.worker.model import ToxicityModel

    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS', '2')))
    registry = registry_repository()
    data = data_repository()
    artifacts = ModelRegistry()
    config = TrainingConfig.from_environment()
    run_id = hashlib.sha256(run_id.encode()).hexdigest()[:24] if run_id else uuid4().hex
    with registry.connect() as lock:
        if not lock.execute('SELECT pg_try_advisory_lock(731903) AS acquired').fetchone()['acquired']:
            return {'status': 'skipped', 'reason': 'Обучение уже идёт'}
        existing = registry.get_run_details(run_id)
        if existing and existing['status'] in ('published', 'rejected', 'skipped', 'cancelled', 'timed_out'):
            if existing['status'] == 'published':
                artifacts._point_to(registry.selected_version())
            return existing
        base = existing['base_version'] if existing else registry.selected_version()
        run = registry.create_run(run_id, base, config.to_dict())
        if run['parameters'].get('protocol') != 3:
            registry.finish_run(run_id, 'cancelled', 'Старый запуск: создайте новый')
            return registry.get_run_details(run_id)
        config = TrainingConfig(**run['parameters'])
        if run['snapshot'] and (run['snapshot']['train']['count'] != config.max_train_examples or run['snapshot']['validation'].get('scope') != 'fixed' or 'example_ids' not in run['snapshot']['train']):
            registry.finish_run(run_id, 'cancelled', 'Старый снимок: создайте новый')
            return registry.get_run_details(run_id)
        try:
            if existing and existing['candidate_version']:
                version = existing['candidate_version']
                evaluations = {row['version']: row['metrics'] for row in existing['evaluations']}
                if base in evaluations and version in evaluations:
                    staged = artifacts.root / 'runs' / run_id / 'candidate'
                    directory = artifacts.versions / version
                    manifest = artifacts._inspect(directory if directory.exists() else staged)
                    publish_candidate(registry, artifacts, run_id, base, staged, manifest,
                                      evaluations[base], evaluations[version], config)
                    return registry.get_run_details(run_id)
            with registry.connect() as db:
                db.execute("UPDATE training_runs SET status = 'running', reason = NULL, finished_at = NULL WHERE run_id = %s", (run_id,))
            directory = artifacts.root / 'runs' / run_id
            snapshot = run['snapshot'] or data.export_training_snapshot(
                directory / 'data', registry.learned_example_ids(), config.max_train_examples,
                initial_only=not registry.initial_training_done())
            registry.set_stage(run_id, 'Снимок')
            if snapshot['train']['count'] != config.max_train_examples:
                registry.save_snapshot(run_id, snapshot)
                registry.finish_run(run_id, 'skipped', 'Недостаточно данных для полного снимка')
                return registry.get_run_details(run_id)
            if len(snapshot['train'].get('new_example_ids', snapshot['train']['example_ids'])) < config.min_new_examples:
                registry.save_snapshot(run_id, snapshot)
                registry.finish_run(run_id, 'skipped', 'Недостаточно новых примеров')
                return registry.get_run_details(run_id)
            verify_snapshot(snapshot)
            registry.save_snapshot(run_id, snapshot)
            train, validation = load_rows(snapshot['train']['path']), load_rows(snapshot['validation']['path'])
            if {row['label'] for row in train} != {0, 1}:
                registry.finish_run(run_id, 'skipped', 'В новой порции нужны оба класса')
                return registry.get_run_details(run_id)
            model = ToxicityModel(artifacts, version=base)
            snapshot.pop('cache', None)
            registry.save_snapshot(run_id, snapshot)
            registry.set_stage(run_id, 'Подготовка валидации')
            validation = build_feature_rows(model, validation)
            baseline = evaluate_features(model, validation)
            registry.save_evaluation(run_id, base, snapshot['validation']['sha256'], baseline)
            registry.set_stage(run_id, 'Подготовка обучения')
            train = build_feature_rows(model, train)
            registry.set_stage(run_id, 'Обучение')
            candidate = train_candidate(model, train, validation, config,
                                        lambda epoch, metrics: registry.record_epoch_metrics(run_id, epoch, metrics), prepared=True)
            snapshot['train']['trained_example_ids'] = candidate.pop('trained_example_ids')
            registry.save_snapshot(run_id, snapshot)
            registry.set_stage(run_id, 'Публикация')
            version = 'ft-' + run_id
            staged = directory / 'candidate'
            manifest = save_candidate_bundle(model, artifacts.get_version(base)[1], staged, version, base)
            del model
            checked = ToxicityModel(artifacts, bundle=(staged, artifacts._inspect(staged)))
            checked.score('Проверка модели')
            del checked
            registry.save_evaluation(run_id, version, snapshot['validation']['sha256'], candidate)
            register_candidate(registry, run_id, base, staged, manifest)
            publish_candidate(registry, artifacts, run_id, base, staged, manifest, baseline, candidate, config)
            return registry.get_run_details(run_id)
        except Exception as error:
            if registry.get_run_details(run_id)['status'] != 'published':
                registry.finish_run(run_id, 'failed', str(error))
            raise


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id')
    parser.add_argument('--child', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.child:
        result = run_training_pipeline(args.run_id)
        logging.info('Обучение: %s', result['status'])
    else:
        from src.training.runner import supervise_run
        supervise_run(args.run_id or uuid4().hex)
