"""Perf input files saved as UTF-8 with a byte order mark, as some Windows tools do."""

import json
from pathlib import Path
from typing import Any

import pytest

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.api.openai_api import OpenaiPlugin
from evalscope.perf.plugin.api.openai_responses_api import OpenAIResponsesPlugin
from evalscope.perf.plugin.registry import DatasetRegistry
from evalscope.perf.utils.db_util import load_prompt

BODIES = [{'messages': [{'role': 'user', 'content': text}]} for text in ('one', 'two')]
PAIRS = [{'query': 'q1', 'documents': ['a']}, {'query': 'q2', 'documents': ['b']}]


def _json_lines(rows: list[Any]) -> str:
    return '\n'.join(json.dumps(row) for row in rows)


@pytest.mark.parametrize(
    ('dataset', 'file_name', 'content', 'expected'),
    [
        ('line_by_line', 'data.jsonl', _json_lines(BODIES), BODIES),
        ('custom', 'data.txt', 'one\ntwo\n', ['one', 'two']),
        ('longalpaca', 'data.json', json.dumps([{'instruction': 'one'}, {'instruction': 'two'}]), ['one', 'two']),
        ('embedding', 'data.txt', 'one\ntwo\n', ['one', 'two']),
        ('embedding', 'data.json', '["one", "two"]', ['one', 'two']),
        ('embedding', 'data.jsonl', _json_lines([{'text': 'one'}, {'text': 'two'}]), ['one', 'two']),
        ('rerank', 'data.json', json.dumps(PAIRS), PAIRS),
        ('rerank', 'data.jsonl', _json_lines(PAIRS), PAIRS),
    ],
)
def test_dataset_file_with_bom_keeps_its_first_row(
    tmp_path: Path, dataset: str, file_name: str, content: str, expected: list[Any]
) -> None:
    path = tmp_path / file_name
    path.write_text(content, encoding='utf-8-sig')
    args = Arguments(model='m', dataset=dataset, dataset_path=str(path), min_prompt_length=0, apply_chat_template=False)

    assert list(DatasetRegistry.get_class(dataset)(args).build_messages()) == expected


def test_workload_trace_with_bom_loads(tmp_path: Path) -> None:
    path = tmp_path / 'trace.jsonl'
    path.write_text(_json_lines([{'timestamp': 0.0, 'body': body} for body in BODIES]), encoding='utf-8-sig')
    args = Arguments(model='m', dataset='workload_trace', dataset_path=str(path), open_loop=True, rate=1, number=2)

    assert len(list(DatasetRegistry.get_class('workload_trace')(args).build_messages())) == 2


@pytest.mark.parametrize('plugin', [OpenaiPlugin, OpenAIResponsesPlugin])
def test_query_template_file_with_bom_loads(tmp_path: Path, plugin: type) -> None:
    path = tmp_path / 'request.json'
    path.write_text('{"top_k": 7}', encoding='utf-8-sig')
    args = Arguments(model='m', query_template=f'@{path}')

    assert plugin(args).build_request([{'role': 'user', 'content': 'hi'}])['top_k'] == 7


def test_prompt_file_with_bom_is_plain_text(tmp_path: Path) -> None:
    path = tmp_path / 'prompt.txt'
    path.write_text('hi', encoding='utf-8-sig')

    assert load_prompt(f'@{path}') == 'hi'
