import pytest

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.api.openai_embedding_api import OpenaiEmbeddingPlugin
from evalscope.perf.plugin.api.openai_rerank_api import OpenaiRerankPlugin


@pytest.mark.parametrize('dataset', ['embedding_batch', 'random_embedding_batch'])
def test_embedding_dataset_batch_size_is_not_sent_to_api(dataset: str) -> None:
    args = Arguments(model='model', dataset=dataset, extra_args={'batch_size': 4, 'dimensions': 128})
    request = OpenaiEmbeddingPlugin(args).build_request(['one', 'two'])
    assert request == {'model': 'model', 'input': ['one', 'two'], 'dimensions': 128}
    assert args.extra_args == {'batch_size': 4, 'dimensions': 128}


def test_random_rerank_dataset_options_are_not_sent_to_api() -> None:
    args = Arguments(model='model', dataset='random_rerank',
                     extra_args={'num_documents': 5, 'document_length_ratio': 3, 'top_n': 2})
    request = OpenaiRerankPlugin(args).build_request({'query': 'q', 'documents': ['a', 'b']})
    assert request == {'model': 'model', 'query': 'q', 'documents': ['a', 'b'], 'top_n': 2}
    assert args.extra_args == {'num_documents': 5, 'document_length_ratio': 3, 'top_n': 2}


@pytest.mark.parametrize('plugin,option', [
    (OpenaiEmbeddingPlugin, 'batch_size'),
    (OpenaiRerankPlugin, 'num_documents'),
])
def test_other_datasets_preserve_custom_api_arguments(plugin, option: str) -> None:
    args = Arguments(model='model', dataset='openqa', extra_args={option: 4})
    assert plugin(args).build_request('query')[option] == 4
