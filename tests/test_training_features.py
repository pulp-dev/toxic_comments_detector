import torch

from src.training.config import TrainingConfig
from src.training.evaluate import evaluate_features
from src.training.train import build_feature_rows, train_candidate


def tiny_model(tmp_path):
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
    from src.worker.model import ToxicityModel

    vocab = tmp_path / 'vocab.txt'
    vocab.write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ntrain\nтекст\n')
    model = ToxicityModel.__new__(ToxicityModel)
    model.tokenizer = BertTokenizerFast(vocab_file=str(vocab))
    model.model = BertForSequenceClassification(BertConfig(vocab_size=7, hidden_size=16,
        num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, max_position_embeddings=32)).eval()
    model.version, model.threshold, model.toxic_class = 'tiny', .5, 1
    model.max_length, model.overlap = 16, 2
    return model


def test_prepared_features_match_inference_and_include_long_texts(tmp_path):
    model = tiny_model(tmp_path)
    rows = [dict(example_id='short', text='train текст', label=0),
            dict(example_id='long', text='train текст ' * 30, label=1)]
    prepared = build_feature_rows(model, rows)
    assert len(prepared[1]['features']) > 1
    for raw, item in zip(rows, prepared):
        with torch.no_grad():
            actual = model.model.classifier(item['features']).softmax(-1)[:, 1].max().item()
        assert abs(actual - model.score(raw['text'])['toxicity_score']) < 1e-6
    encoder = {name: value.clone() for name, value in model.model.bert.state_dict().items()}
    head = model.model.classifier.weight.detach().clone()
    epochs = []
    metrics = train_candidate(model, prepared, prepared, TrainingConfig(batch_size=2),
                              lambda epoch, values: epochs.append(values), prepared=True)
    assert metrics['trained_example_ids'] == ['short', 'long']
    assert epochs[0]['trained_count'] == 2
    assert epochs[0]['excluded_long'] == 0
    assert not torch.equal(head, model.model.classifier.weight)
    assert all(torch.equal(value, model.model.bert.state_dict()[name]) for name, value in encoder.items())
    assert evaluate_features(model, prepared)['count'] == 2
