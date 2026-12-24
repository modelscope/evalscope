"""Prompt token accounting for embedding requests without server usage."""

import json
from unittest.mock import Mock

import pytest

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.api.openai_embedding_api import OpenaiEmbeddingPlugin
from evalscope.perf.utils.benchmark_util import BenchmarkData, MetricsAccumulator


@pytest.mark.parametrize(('tokens', 'expected'), [([100, 55, 0], 3), ([[100, 55], [3, 0, 100]], 5)])
def test_embedding_counts_token_ids_without_usage(tokens: list, expected: int) -> None:
    plugin = OpenaiEmbeddingPlugin(Arguments(model='test', api='openai_embedding'))
    body = plugin.build_request({'input': tokens})
    output = BenchmarkData(request=json.dumps(body), response_messages=[{'object': 'list'}], success=True)
    metrics = MetricsAccumulator()
    metrics.update(output, plugin)
    assert output.prompt_tokens == metrics.total_prompt_tokens == expected
    assert output.completion_tokens == 0


def test_embedding_prefers_usage_and_never_reencodes_ids() -> None:
    plugin = OpenaiEmbeddingPlugin(Arguments(model='test', api='openai_embedding'))
    plugin.tokenizer = Mock()
    request = json.dumps({'input': [[1, 2], [3]]})
    assert plugin.parse_responses([{'usage': {'prompt_tokens': 7}}], request) == (7, 0)
    assert plugin.parse_responses([{}], request) == (3, 0)
    plugin.tokenizer.encode.assert_not_called()


@pytest.mark.parametrize('inputs', ['one two three', ['one', 'two three']])
def test_embedding_estimates_text_with_tokenizer(inputs: str | list[str]) -> None:
    plugin = OpenaiEmbeddingPlugin(Arguments(model='test', api='openai_embedding'))
    request = json.dumps({'input': inputs})
    assert plugin.parse_responses([{}], request) == (0, 0)
    plugin.tokenizer = Mock()
    plugin.tokenizer.encode.side_effect = lambda text, add_special_tokens: text.split()
    assert plugin.parse_responses([{}], request) == (3, 0)


@pytest.mark.parametrize('inputs', [[True], [1, 'two'], [[1], ['two']]])
def test_embedding_does_not_count_malformed_tokens(inputs: list) -> None:
    plugin = OpenaiEmbeddingPlugin(Arguments(model='test', api='openai_embedding'))
    plugin.tokenizer = Mock()
    assert plugin.parse_responses([{}], json.dumps({'input': inputs})) == (0, 0)
    plugin.tokenizer.encode.assert_not_called()
