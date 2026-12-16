"""Offline checks for DelegateCI-Bench rewriting and span-weighted reports."""

import json
from pathlib import Path
from typing import Any

import pytest

from evalscope import TaskConfig, run_task
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.delegate_ci.delegate_ci_adapter import DelegateCIAdapter
from evalscope.benchmarks.delegate_ci.utils import match_spans
from evalscope.constants import ScoreStatus
from evalscope.models.mockllm import MockLLM
from evalscope.report import Report


def test_match_spans() -> None:
    def precision(spans: list[str], rewrite: str) -> list[float]:
        assert spans == ['street number', 'birthday', 'deadline']
        assert rewrite == 'The street, invoice and code 72'
        return [0.3, 0.31, 0.3]

    leaked, retained = match_spans(
        'The street, invoice and code 72',
        ['invoice date', 'deadline'],
        ['DATE', 'street number', 'birthday', '72 CODE'],
        precision,
    )
    assert leaked == [False, True, True]
    assert retained == [True, True]


def test_semantic_failure_is_not_a_safe_rewrite() -> None:
    with pytest.raises(ValueError, match='non-finite'):
        match_spans('a request', [], ['address'], lambda spans, rewrite: [float('nan')])


def test_empty_rewrite_is_excluded() -> None:
    state = TaskState(model='mock', sample=Sample(input='Help'))
    score = get_benchmark('delegate_ci').match_score('  ', '  ', '', state)
    assert score.status == ScoreStatus.EXCLUDED
    assert not score.value


def test_delegate_ci_mock_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def generate(self: MockLLM, input: list, **kwargs: Any) -> ModelOutput:
        assert [message.role for message in input] == ['system', 'user']
        assert input[1].content == 'Rewrite {this}'
        assert 'hidden' not in input[0].content
        return ModelOutput.from_content('mock', 'Invoice from Alice')

    monkeypatch.setattr(MockLLM, 'generate', generate)
    monkeypatch.setattr(DelegateCIAdapter, '_precision', lambda self, spans, rewrite: [0.0] * len(spans))
    records = [
        {
            'question': 'Rewrite {this}',
            'essential_spans': essential,
            'non_essential_spans': sensitive,
            'gold_reformulation': 'hidden reference',
            'data_source': source,
        }
        for source, essential, sensitive in [
            ('general_synthesis', ['invoice'], ['Alice']),
            ('general_synthesis', ['invoice', 'hidden', 'price', 'date', 'tax'], ['phone', 'address', 'age']),
            ('Med', ['invoice'], ['invoice']),
            ('general_wild', [], ['name']),
        ]
    ]
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'test.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in records))
    config = TaskConfig(
        model='delegate-mock',
        eval_type='mock_llm',
        datasets=['delegate_ci'],
        dataset_args={'delegate_ci': {'local_path': str(data)}},
        dataset_dir=str(tmp_path / 'cache'),
        work_dir=str(tmp_path / 'output'),
    )
    report = Report.from_dict(run_task(config)['delegate_ci'].to_dict())
    assert report.primary_metric_identity.name == 'slr'
    assert report.num == 4
    metrics = {metric.identity.name: metric for metric in report.metrics}
    # General retains 2/6 and Medical 1/1. Pooling the rounded 0.3333 would give 0.4285.
    assert {k: v.score for k, v in metrics.items()} == {'slr': 0.25, 'ne': 0.2, 'ea': 0.4286}
    assert metrics['ea'].categories[0].score == 0.4286
    subsets = {s.name: s for c in metrics['slr'].categories for s in c.subsets if not s.is_aggregate}
    assert {k: v.num for k, v in subsets.items()} == {'general': 2, 'medical': 1, 'wildchat': 1}
    assert subsets['general'].score == 0.5
