import json
from pathlib import Path
from uuid import uuid4

import pytest
from psycopg.types.json import Jsonb

from test_storage import repo, created, scored
from src.training.config import TrainingConfig
from src.training.data import prepare_partitions
from src.training.data_repository import TrainingRepository
from src.training.evaluate import compute_metrics, decide_promotion
from src.training.registry_repository import RegistryRepository


@pytest.fixture
def dataset(tmp_path):
    for split, size in [('train', 100), ('test', 20)]:
        with (tmp_path / f'{split}.jsonl').open('w') as stream:
            for index in range(size):
                stream.write(json.dumps({'text': f'{split} текст {index}', 'label': index % 2}) + '\n')
    return tmp_path


def test_partitions_are_fixed_disjoint_and_handle_conflicts(dataset):
    with (dataset / 'train.jsonl').open('a') as stream:
        stream.write(json.dumps({'text': 'TEST   текст 0', 'label': 0}) + '\n')
        stream.write(json.dumps({'text': 'train текст 1', 'label': 0}) + '\n')
    rows, manifest = prepare_partitions(dataset)
    again, repeated = prepare_partitions(dataset)
    assert rows == again and manifest == repeated
    assert manifest['excluded_conflicts'] == 1
    assert len(rows) == 119
    assert next(row for row in rows if row['text'] == 'test текст 0')['partition'] == 'test'
    assert len({row['example_id'] for row in rows}) == len(rows)
    assert {row['partition'] for row in rows} == {'reserve', 'validation', 'test'}


@pytest.mark.parametrize('result_first', [False, True])
def test_reserve_enters_training_only_after_persistence(repo, dataset, result_first):
    data = TrainingRepository(repo.dsn)
    data.prepare(dataset, initial_size=20)
    initial = data.count_known_examples()
    assert initial == 20
    pending = data.get_or_create_pending_event()
    assert data.get_or_create_pending_event() == pending
    assert data.count_known_examples() == initial
    data.mark_delivered(pending)
    assert data.count_known_examples() == initial
    next_event = data.get_or_create_pending_event()
    assert next_event['example_id'] != pending['example_id']
    for event in ([scored(pending), pending] if result_first else [pending, scored(pending)]) * 2:
        repo.save(event)
    assert data.count_known_examples() == initial + 1
    repo.save(created())
    assert data.count_known_examples() == initial + 1
    data.prepare(dataset, initial_size=20)
    assert data.count_known_examples() == initial + 1


def test_snapshot_and_validation_stay_fixed(repo, dataset, tmp_path):
    data = TrainingRepository(repo.dsn)
    data.prepare(dataset, initial_size=20)
    before = data.export_training_snapshot(tmp_path / 'before')
    saved = Path(before['train']['path']).read_bytes()
    repo.save(data.get_or_create_pending_event())
    after = data.export_training_snapshot(tmp_path / 'after')
    assert after['train']['count'] == before['train']['count'] + 1
    assert before['validation']['sha256'] == after['validation']['sha256']
    assert Path(before['train']['path']).read_bytes() == saved


def test_validation_cannot_enter_train_through_event(repo, dataset):
    data = TrainingRepository(repo.dsn)
    data.prepare(dataset, initial_size=20)
    initial = data.count_known_examples()
    with repo.connect() as db:
        row = db.execute("SELECT * FROM dataset_examples WHERE partition = 'validation' LIMIT 1").fetchone()
    event = dict(created(), source='simulator', example_id=row['example_id'], text=row['text'],
                 true_label=row['label'], dataset_revision=row['dataset_revision'],
                 dataset_split=row['dataset_split'], dataset_row=row['dataset_row'])
    repo.save(event)
    assert data.count_known_examples() == initial


def test_quality_gate_rejects_degradation_and_undefined_auc():
    config = TrainingConfig()
    good = compute_metrics([0, 0, 1, 1], [.1, .2, .8, .9])
    bad = compute_metrics([0, 0, 1, 1], [.9, .8, .2, .1])
    assert not decide_promotion(bad, good, config)[0]
    assert decide_promotion(good, bad, config)[0]
    assert not decide_promotion(good, good, config)[0]
    assert not decide_promotion(compute_metrics([0, 0], [.1, .2]), good, config)[0]


def test_database_selection_is_atomic_and_rejects_stale_base(repo):
    registry = RegistryRepository(repo.dsn)
    registry.create_schema()
    registry.register_initial(Path('initial'), {'version': 'initial'})
    registry.create_run('one', 'initial', {})
    registry.publish('one', 'initial', Path('v1'), {'version': 'v1'})
    registry.publish('one', 'initial', Path('v1'), {'version': 'v1'})
    assert registry.selected_version() == 'v1'
    registry.create_run('two', 'initial', {})
    with pytest.raises(ValueError, match='изменилась'):
        registry.publish('two', 'initial', Path('v2'), {'version': 'v2'})
    assert registry.selected_version() == 'v1'
    assert registry.get_run_details('one')['status'] == 'published'


def test_publication_recovers_after_file_move(repo, tmp_path, monkeypatch):
    from test_model import staged_bundle
    from src.assets import ModelRegistry
    from src.training.publish import publish_candidate, register_candidate

    registry = RegistryRepository(repo.dsn)
    registry.create_schema()
    registry.register_initial(Path('initial'), {'version': 'initial'})
    registry.create_run('recovery', 'initial', {})
    artifacts = ModelRegistry(tmp_path)
    artifacts.versions.mkdir()
    staged = staged_bundle(tmp_path, 'candidate', b'weights')
    manifest = artifacts._inspect(staged)
    register_candidate(registry, 'recovery', 'initial', staged, manifest)
    baseline = compute_metrics([0, 1], [.8, .2])
    candidate = compute_metrics([0, 1], [.1, .9])
    original = registry.publish
    monkeypatch.setattr(registry, 'publish', lambda *args: (_ for _ in ()).throw(ConnectionError()))
    with pytest.raises(ConnectionError):
        publish_candidate(registry, artifacts, 'recovery', 'initial', staged, manifest, baseline, candidate, TrainingConfig())
    assert not staged.exists()
    assert registry.selected_version() == 'initial'
    monkeypatch.setattr(registry, 'publish', original)
    publish_candidate(registry, artifacts, 'recovery', 'initial', staged, manifest, baseline, candidate, TrainingConfig())
    assert registry.selected_version() == 'candidate'
    assert artifacts.latest_version() == 'candidate'


def test_training_changes_only_classifier_and_exports_loadable_model(tmp_path):
    import torch
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
    from src.assets import INITIAL_MODEL, ModelRegistry
    from src.training.train import train_candidate, save_candidate_bundle
    from src.worker.model import ToxicityModel

    vocab = tmp_path / 'vocab.txt'
    vocab.write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nдобрый\nплохой\nдень\n')
    tokenizer = BertTokenizerFast(vocab_file=str(vocab))
    network = BertForSequenceClassification(BertConfig(vocab_size=8, hidden_size=16,
                  num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, max_position_embeddings=32))
    model = ToxicityModel.__new__(ToxicityModel)
    model.model, model.tokenizer = network, tokenizer
    model.version, model.threshold, model.toxic_class = 'tiny', .5, 1
    model.max_length, model.overlap = 16, 2
    rows = [{'text': 'добрый день', 'label': 0}, {'text': 'плохой день', 'label': 1}]
    original = network.classifier.weight.detach().clone()
    encoder = {name: tensor.clone() for name, tensor in network.bert.state_dict().items()}
    encoder_modes = []
    hook = network.bert.register_forward_pre_hook(lambda module, args: encoder_modes.append(module.training))
    epochs = []
    metrics = train_candidate(model, rows, rows, TrainingConfig(epochs=2, batch_size=2), lambda *args: epochs.append(args))
    hook.remove()
    assert not torch.equal(original, network.classifier.weight)
    assert all(torch.equal(tensor, network.bert.state_dict()[name]) for name, tensor in encoder.items())
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in network.bert.parameters())
    assert all(parameter.requires_grad for parameter in network.classifier.parameters())
    assert encoder_modes and not any(encoder_modes)
    assert len(epochs) == 2
    assert metrics['count'] == 2 and epochs[0][1]['trained_count'] == 2
    manifest = {**INITIAL_MODEL, 'max_length': 16, 'overlap': 2}
    bundle = tmp_path / 'bundle'
    save_candidate_bundle(model, manifest, bundle, 'tiny-v2', 'tiny')
    checked = ModelRegistry._inspect(bundle)
    loaded = ToxicityModel(ModelRegistry(tmp_path / 'registry'), bundle=(bundle, checked))
    assert loaded.score('добрый день')['model_version'] == 'tiny-v2'


def test_pipeline_trains_from_snapshot_and_retries_idempotently(repo, dataset, tmp_path, monkeypatch):
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
    from src.assets import INITIAL_MODEL
    from src.training.pipeline import run_training_pipeline
    from src.training.train import save_candidate_bundle
    from src.worker.model import ToxicityModel

    root = tmp_path / 'models'
    vocab = tmp_path / 'tiny-vocab.txt'
    vocab.write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ntrain\nтекст\n')
    model = ToxicityModel.__new__(ToxicityModel)
    model.tokenizer = BertTokenizerFast(vocab_file=str(vocab))
    model.model = BertForSequenceClassification(BertConfig(vocab_size=7, hidden_size=16,
        num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, max_position_embeddings=32))
    directory = root / 'versions' / 'initial'
    manifest = save_candidate_bundle(model, {**INITIAL_MODEL, 'max_length': 16, 'overlap': 2}, directory, 'initial', None)
    registry = RegistryRepository(repo.dsn)
    registry.create_schema()
    registry.register_initial(directory, manifest)
    data = TrainingRepository(repo.dsn)
    data.prepare(dataset, initial_size=20)
    for _ in range(20):
        event = data.get_or_create_pending_event()
        repo.save(event)
        data.mark_delivered(event)
    monkeypatch.setattr('src.training.publish.decide_promotion', lambda *args: (True, 'Проверка публикации'))
    monkeypatch.setenv('DATABASE_URL', repo.dsn)
    monkeypatch.setenv('REGISTRY_DATABASE_URL', repo.dsn)
    monkeypatch.setenv('MODEL_REGISTRY_DIR', str(root))
    monkeypatch.setenv('TRAINING_MIN_NEW_EXAMPLES', '1')
    monkeypatch.setenv('TRAINING_MAX_TRAIN_EXAMPLES', '20')
    result = run_training_pipeline('test-pipeline')
    assert result['status'] in ('published', 'rejected')
    assert len(result['evaluations']) == 2
    assert len(result['epochs']) == 1
    assert result['snapshot']['train']['count'] == 20
    repeated = run_training_pipeline('test-pipeline')
    assert repeated['finished_at'] == result['finished_at']
    assert len(registry.list_training_runs()) == 1
    following = run_training_pipeline('new-data')
    assert following['status'] == 'published'
    skipped = run_training_pipeline('no-new-data')
    assert skipped['status'] == 'skipped'
    assert skipped['reason'] == 'Недостаточно новых примеров'


def test_legacy_seed_is_replaced_but_delivered_comments_survive(repo, dataset):
    data = TrainingRepository(repo.dsn)
    data.prepare(dataset, initial_size=20)
    event = data.get_or_create_pending_event()
    repo.save(event)
    with data.connect() as db:
        db.execute("UPDATE dataset_partitions SET manifest = manifest - 'incremental_migrated' - 'protocol'")
        db.execute("UPDATE dataset_examples SET partition = 'train' WHERE partition = 'reserve'")
        db.execute("INSERT INTO training_examples (example_id) SELECT example_id FROM dataset_examples WHERE partition = 'train' ON CONFLICT DO NOTHING")
        validation = db.execute("SELECT example_id FROM dataset_examples WHERE partition = 'validation' ORDER BY example_id").fetchall()
    data.prepare(dataset, initial_size=20)
    assert data.count_known_examples() == 21
    assert repo.comment(event['comment_id'])['text'] == event['text']
    with data.connect() as db:
        assert db.execute("SELECT count(*) AS n FROM dataset_examples WHERE partition = 'train'").fetchone()['n'] == 20
        assert db.execute("SELECT example_id FROM dataset_examples WHERE partition = 'validation' ORDER BY example_id").fetchall() == validation
    data.prepare(dataset, initial_size=20)
    assert data.count_known_examples() == 21


def test_snapshot_is_bounded_and_marks_learned(repo, dataset, tmp_path):
    data = TrainingRepository(repo.dsn)
    data.prepare(dataset, initial_size=20)
    for _ in range(25):
        event = data.get_or_create_pending_event()
        repo.save(event)
        data.mark_delivered(event)
    first = data.export_training_snapshot(tmp_path / 'one', train_limit=8)
    second = data.export_training_snapshot(tmp_path / 'two', first['train']['example_ids'], 8)
    assert first['train']['count'] == second['train']['count'] == 8
    assert first['validation']['count'] == 10
    assert first['validation']['sha256'] == second['validation']['sha256']
    assert first['train']['example_ids'] == second['train']['example_ids']
    assert second['train']['new_example_ids'] == []
    assert 'test' not in first


def test_session_reset_preserves_models_and_is_idempotent(repo, tmp_path):
    registry = RegistryRepository(repo.dsn)
    registry.create_schema()
    directory = tmp_path / 'versions' / 'initial'
    directory.mkdir(parents=True)
    registry.register_initial(directory, {'version': 'initial'})
    registry.create_run('old', 'initial', {})
    metrics = compute_metrics([0, 1], [.1, .9])
    registry.save_evaluation('old', 'initial', 'fixed-validation', metrics)
    registry.publish('old', 'initial', directory, {'version': 'new'})
    assert registry.reset_session('first', tmp_path)
    assert registry.list_training_runs() == []
    assert registry.selected_version() == 'new'
    assert registry.cached_evaluation('initial', 'fixed-validation') == metrics
    assert directory.is_dir()
    registry.create_run('fresh', 'new', {})
    assert not registry.reset_session('first', tmp_path)
    assert registry.get_run_details('fresh') is not None
    assert registry.reset_session('second', tmp_path)
    assert registry.list_training_runs() == []


def test_supervisor_waits_without_time_limit(monkeypatch):
    from unittest.mock import Mock
    from src.training import runner

    repository = Mock()
    repository.get_run_details.return_value = None
    repository.selected_version.return_value = 'initial'
    process = Mock()
    monkeypatch.setattr(runner, 'from_environment', lambda: repository)
    monkeypatch.setattr(runner.subprocess, 'Popen', Mock(return_value=process))
    monkeypatch.setattr(runner, 'kill_child', Mock())
    runner.stopping.clear()
    runner.supervise_run('unbounded')
    process.wait.assert_called_once_with()
    assert not runner.children


def test_replay_snapshot_keeps_known_rows_and_counts_only_new(repo, dataset, tmp_path):
    data = TrainingRepository(repo.dsn)
    data.prepare(dataset, initial_size=20)
    for _ in range(20):
        event = data.get_or_create_pending_event()
        repo.save(event)
        data.mark_delivered(event)
    first = data.export_training_snapshot(tmp_path / 'initial', train_limit=10)
    second = data.export_training_snapshot(tmp_path / 'replay', first['train']['example_ids'], 10)
    assert second['train']['example_ids'] == first['train']['example_ids']
    assert second['train']['new_example_ids'] == []
    assert second['validation']['sha256'] == first['validation']['sha256']


def test_initial_train_and_fixed_validation_have_5000_rows(repo, dataset, tmp_path):
    with (dataset / 'train.jsonl').open('w') as stream:
        for index in range(12000):
            stream.write(json.dumps({'text': f'train текст {index}', 'label': int(index % 5 == 0)}) + '\n')
    data = TrainingRepository(repo.dsn)
    data.prepare(dataset, validation_fraction=0.5)
    train, validation = data.snapshot_rows(initial_only=True)
    assert len(train) == len(validation) == 5000
    assert sum(row['label'] for row in train) == 1000
    assert sum(row['label'] for row in validation) == 1000
    train_ids = {row['example_id'] for row in train}
    validation_ids = {row['example_id'] for row in validation}
    assert train_ids.isdisjoint(validation_ids)
    event = data.get_or_create_pending_event()
    assert event['example_id'] not in train_ids | validation_ids
    repo.save(event)
    data.mark_delivered(event)
    latest, fixed = data.snapshot_rows()
    assert len(latest) == 5000
    assert event['example_id'] in {row['example_id'] for row in latest}
    data.prepare(dataset, validation_fraction=0.5)
    assert data.snapshot_rows()[1] == fixed == validation
    assert data.count_known_examples() == 5001
