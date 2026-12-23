"""Tests for reading prompts from a file with ``--dataset custom``."""

from pathlib import Path

import pytest

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.datasets.custom import CustomDatasetPlugin


@pytest.mark.parametrize(
    'endpoint, expected',
    [
        ('completions', ['first', 'second']),
        ('chat/completions', [[{'role': 'user', 'content': 'first'}], [{'role': 'user', 'content': 'second'}]]),
    ],
)
def test_blank_lines_are_not_sent_as_empty_prompts(tmp_path: Path, endpoint: str, expected: list) -> None:
    path = tmp_path / 'prompts.txt'
    path.write_text('first\n\nsecond\n   \n', encoding='utf-8')
    args = Arguments(
        model='test-model',
        url=f'http://localhost:8080/v1/{endpoint}',
        dataset='custom',
        dataset_path=str(path),
    )

    assert list(CustomDatasetPlugin(args).build_messages()) == expected
