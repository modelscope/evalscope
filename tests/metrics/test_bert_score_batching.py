from unittest.mock import Mock

import pytest

from evalscope.metrics.nlp.metrics import BertScore


def test_bert_score_uses_configured_batch_size(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip('torch')
    from evalscope.metrics.nlp.bert_score import scorer

    # Keep the real metric and scorer, replacing model loading and the GPU computation.
    monkeypatch.setattr(scorer, 'get_tokenizer', Mock(return_value=Mock(sep_token_id=1, cls_token_id=2)))
    monkeypatch.setattr(scorer, 'get_model', Mock(return_value=Mock()))
    compute = Mock(return_value=torch.tensor([[0.5, 0.5, 0.5]]))
    monkeypatch.setattr(scorer, 'bert_cos_score_idf', compute)

    class LocalBertScore(BertScore):
        pass

    metric = LocalBertScore(model_type='bert-base-chinese', device='cpu', batch_size=8)
    assert metric('a', 'b') == 0.5
    assert compute.call_args.kwargs['batch_size'] == 8

    metric.scorer.score(['a'], ['b'], batch_size=2)
    assert compute.call_args.kwargs['batch_size'] == 2
    metric('a', 'b')
    assert compute.call_args.kwargs['batch_size'] == 8

    default = LocalBertScore(model_type='bert-base-chinese', device='cpu')
    default('a', 'b')
    assert compute.call_args.kwargs['batch_size'] == 64
