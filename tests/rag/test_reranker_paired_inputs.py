import sys
from types import ModuleType, SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
from torch.utils.data import DataLoader

from evalscope.backend.rag_eval.models.reranker import APIReranker, CrossEncoderReranker


@pytest.fixture(params=['api', 'local'])
def reranker(request, monkeypatch, tmp_path):
    calls = []
    if request.param == 'api':
        def post(session, url, *, json, **kwargs):
            calls.extend((json['query'], doc) for doc in json['documents'])
            return SimpleNamespace(
                status_code=200,
                raise_for_status=lambda: None,
                json=lambda: {'results': [
                    {'index': index, 'relevance_score': 1.0}
                    for index, _ in enumerate(json['documents'])
                ]},
            )

        monkeypatch.setattr('requests.Session.post', post)
        return APIReranker('fixture', 'https://fixture.invalid/v1', api_key='test-key'), calls

    class Config(dict):
        pad_token_id = 0

    class FakeCrossEncoder:

        def __init__(self, *args, **kwargs):
            self.tokenizer = SimpleNamespace(pad_token='[PAD]')
            self.config = Config(pad_token_id=0)

        def predict(self, sentences, **kwargs):
            calls.extend(sentences)
            return torch.ones(len(sentences))

    model_module = ModuleType('sentence_transformers.cross_encoder')
    model_module.CrossEncoder = FakeCrossEncoder
    package = ModuleType('sentence_transformers')
    package.cross_encoder = model_module
    monkeypatch.setitem(sys.modules, 'sentence_transformers', package)
    monkeypatch.setitem(sys.modules, 'sentence_transformers.cross_encoder', model_module)
    return CrossEncoderReranker(str(tmp_path)), calls


@pytest.mark.parametrize('doc_count', [1, 2, 3])
def test_reranker_requires_one_document_per_query(reranker, doc_count):
    model, calls = reranker
    queries = DataLoader([{'text': 'q0'}, {'text': 'q1'}], batch_size=2)
    documents = DataLoader([{'text': f'd{i}'} for i in range(doc_count)], batch_size=1)

    if doc_count == 2:
        assert model.predict(queries, documents).tolist() == [1.0, 1.0]
        assert list(map(tuple, calls)) == [('q0', 'd0'), ('q1', 'd1')]
    else:
        with pytest.raises(ValueError, match=rf'2 queries.*{doc_count} documents'):
            model.predict(queries, documents)
        assert calls == []
