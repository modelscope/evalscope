# Copyright (c) Alibaba, Inc. and its affiliates.

import json
import sys
from argparse import Namespace
from types import SimpleNamespace
from typing import Callable
from unittest.mock import patch

import pytest

from evalscope.api.registry import get_benchmark
from evalscope.cli.benchmark_info import BenchmarkInfoCMD


@pytest.fixture
def metadata_only(monkeypatch) -> Callable[..., None]:
    from evalscope.api.benchmark import DataAdapter, DefaultDataAdapter
    from evalscope.cli.cli import run_cmd

    monkeypatch.setenv('BUILD_DOC', '1')

    def unexpected(*args, **kwargs) -> None:
        pytest.fail('Metadata export must not load datasets or run evaluation')

    monkeypatch.setattr(DataAdapter, 'load_dataset', unexpected)
    monkeypatch.setattr(DefaultDataAdapter, 'load', unexpected)
    monkeypatch.setattr(DefaultDataAdapter, 'load_dataset', unexpected)
    monkeypatch.setattr('evalscope.run.run_task', unexpected)

    def run(*args: str) -> None:
        monkeypatch.setattr(sys, 'argv', ['evalscope', 'benchmark-info', *args])
        run_cmd()

    return run


@pytest.mark.parametrize('persisted', [True, False])
def test_jsonl_cli_exports_existing_payloads_in_requested_order(metadata_only, capsys, persisted) -> None:
    names = ['mmlu', 'gsm8k']
    data = {
        name: {'meta': {'pretty_name': name, 'description': '中文\nsecond line', 'subset_list': ['example'], 'few_shot_num': 3}}
        for name in names
    } if persisted else {}

    with patch('evalscope.utils.doc_utils.load_benchmark_data', return_value=data):
        expected = []
        for name in names:
            metadata_only(name, '--format', 'json')
            expected.append(json.loads(capsys.readouterr().out))

        metadata_only(*names, '--format', 'jsonl')

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert [json.loads(line) for line in lines] == expected
    if persisted:
        assert '中文' in lines[0]
        assert '\\n' in lines[0]


@pytest.mark.parametrize(
    'flags',
    [
        ['--list'], ['--all'], ['--tag', 'Coding'], ['--update'], ['--compute-stats'],
        ['--translate'], ['--force'], ['--generate-docs'], ['--update-index'],
    ],
)
def test_jsonl_cli_rejects_unsupported_actions_before_dispatch(metadata_only, capsys, flags) -> None:
    with patch('evalscope.api.registry.get_benchmark') as lookup:
        with pytest.raises(SystemExit) as exc:
            metadata_only('gsm8k', '--format', 'jsonl', *flags)
    assert exc.value.code == 2
    lookup.assert_not_called()
    output = capsys.readouterr()
    assert output.out == ''
    assert output.err == f'Error: --format jsonl cannot be combined with {flags[0]}\n'


def test_jsonl_cli_requires_explicit_names(metadata_only, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        metadata_only('--format', 'jsonl')
    assert exc.value.code == 2
    output = capsys.readouterr()
    assert output.out == ''
    assert 'requires explicit benchmark names' in output.err


def test_jsonl_cli_unknown_name_fails_after_prior_record(metadata_only, capsys) -> None:
    metadata_only('gsm8k', '--format', 'json')
    expected = json.loads(capsys.readouterr().out)
    with pytest.raises(SystemExit) as exc:
        metadata_only('gsm8k', 'nonexistent_jsonl_benchmark', '--format', 'jsonl')
    assert exc.value.code == 1
    output = capsys.readouterr()
    assert [json.loads(line) for line in output.out.splitlines()] == [expected]
    assert 'nonexistent_jsonl_benchmark' in output.err


def test_jsonl_cli_exports_installed_metadata(metadata_only, capsys) -> None:
    expected = []
    for name in ('mmlu', 'gsm8k'):
        metadata_only(name, '--format', 'json')
        expected.append(json.loads(capsys.readouterr().out))
    metadata_only('mmlu', 'gsm8k', '--format', 'jsonl')
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == expected


def test_existing_json_cli_preserves_indented_payload(metadata_only, capsys) -> None:
    data = {'name': 'gsm8k', 'description': '中文\nsecond line'}
    with patch('evalscope.utils.doc_utils.load_benchmark_data', return_value={'gsm8k': data}):
        metadata_only('gsm8k', '--format', 'json')
    assert capsys.readouterr().out == json.dumps(data, ensure_ascii=False, indent=2) + '\n'


def test_markdown_fallback_uses_adapter_metadata(capsys) -> None:
    adapter = get_benchmark('mmlu')

    with patch('evalscope.utils.doc_utils.load_benchmark_data', return_value={}):
        BenchmarkInfoCMD(Namespace())._display_markdown(adapter)

    output = capsys.readouterr().out
    assert '# MMLU' in output
    assert '## Overview' in output


@pytest.mark.parametrize('tag,expected', [(None, ['alpha', 'beta']), (['coding'], ['beta']), (['missing'], [])])
def test_list_json_is_parseable_and_filters_tags(capsys, tag, expected) -> None:
    from evalscope.api.registry import BENCHMARK_REGISTRY

    def meta(tags: list[str]) -> SimpleNamespace:
        return SimpleNamespace(tags=tags, data_adapter=None, pretty_name=None, metric_list=['acc'], subset_list=['test'])

    with patch.dict(BENCHMARK_REGISTRY, {'beta': meta(['Coding']), 'alpha': meta([])}, clear=True):
        BenchmarkInfoCMD(Namespace(tag=tag, format='json'))._list_benchmarks()

    records = json.loads(capsys.readouterr().out)
    assert [record['name'] for record in records] == expected
    if records:
        assert records[0]['metrics'] == 1
        assert records[0]['subsets'] == 1
        assert isinstance(records[0]['tags'], list)


def test_list_markdown_uses_a_markdown_table(capsys) -> None:
    from evalscope.api.registry import BENCHMARK_REGISTRY

    meta = SimpleNamespace(tags=['Coding'], data_adapter=None, pretty_name='Demo', metric_list=[], subset_list=[])
    with patch.dict(BENCHMARK_REGISTRY, {'demo': meta}, clear=True):
        BenchmarkInfoCMD(Namespace(tag=None, format='markdown'))._list_benchmarks()
    output = capsys.readouterr().out
    assert '| Name' in output
    assert '| demo' in output
    assert 'Total: 1 benchmarks' in output


def test_list_default_preserves_text_table(capsys) -> None:
    from evalscope.api.registry import BENCHMARK_REGISTRY

    meta = SimpleNamespace(tags=[], data_adapter=None, pretty_name=None, metric_list=[], subset_list=[])
    with patch.dict(BENCHMARK_REGISTRY, {'demo': meta}, clear=True):
        BenchmarkInfoCMD(Namespace(tag=None, format='text'))._list_benchmarks()
    output = capsys.readouterr().out
    assert 'demo' in output
    assert 'Other' in output
    assert 'Total: 1 benchmarks' in output
    assert '| Name' not in output
