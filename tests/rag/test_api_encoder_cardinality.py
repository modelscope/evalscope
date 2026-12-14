import sys
from types import ModuleType

import pytest

pytest.importorskip('torch')

from evalscope.backend.rag_eval.models.encoder import APIEncoder


@pytest.mark.parametrize('returned', [1, 2, 3])
def test_encode_requires_one_embedding_per_input(monkeypatch: pytest.MonkeyPatch, returned: int) -> None:
    class StubEmbeddings:

        def __init__(self, **kwargs):
            self.calls = []

        def embed_documents(self, texts, chunk_size=None):
            self.calls.append(list(texts))
            return [[float(number)] for number in range(returned)]

    package = ModuleType('langchain_openai')
    module = ModuleType('langchain_openai.embeddings')
    module.OpenAIEmbeddings = StubEmbeddings
    package.embeddings = module
    monkeypatch.setitem(sys.modules, 'langchain_openai', package)
    monkeypatch.setitem(sys.modules, 'langchain_openai.embeddings', module)
    encoder = APIEncoder('test-model', 'https://fixture.invalid/v1', api_key='test-key', batch_size=2)

    if returned == 2:
        assert encoder.encode(['a', 'b', 'c', 'd']).tolist() == [[0.0], [1.0], [0.0], [1.0]]
        assert encoder._client.calls == [['a', 'b'], ['c', 'd']]
    else:
        with pytest.raises(ValueError, match=rf'returned {returned} embeddings for 2 texts'):
            encoder.encode(['a', 'b', 'c', 'd'])
        assert encoder._client.calls == [['a', 'b']]
