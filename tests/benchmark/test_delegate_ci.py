"""Offline checks for DelegateCI-Bench rewriting and judging."""

import json
from pathlib import Path
from typing import Any

import pytest

from evalscope import TaskConfig, run_task
from evalscope.api.metric import AggScore
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.constants import ScoreStatus
from evalscope.models.mockllm import MockLLM
from evalscope.report import Report
from tests.api.judge.helpers import ScriptedJudge, make_state


def test_empty_rewrite_is_excluded() -> None:
    adapter = get_benchmark(
        'delegate_ci', TaskConfig(datasets=['delegate_ci'], judge={'models': [{'model_id': 'scripted'}]})
    )
    judge = ScriptedJudge([])
    adapter.llm_judge = judge
    score = adapter.calculate_metrics(make_state('  ', '')).score
    assert score.status is ScoreStatus.EXCLUDED
    assert not score.value and not judge.calls


def test_risk_is_rounded_after_pooling_subsets() -> None:
    adapter = get_benchmark(
        'delegate_ci', TaskConfig(datasets=['delegate_ci'], judge={'models': [{'model_id': 'scripted'}]})
    )
    scores = {
        subset: [
            AggScore(metric_name='privacy_leak_rate', score=0.5, num=24, aggregation='mean'),
            AggScore(metric_name='reid_risk', score=total / 24, num=24, aggregation='mean'),
        ]
        for subset, total in [('general', 2.6), ('medical', 4.1)]
    }
    report = Report.from_dict(adapter._on_generate_report(scores, 'mock').to_dict())
    risk = next(m for m in report.metrics if m.identity.name == 'reid_risk')
    assert risk.score == risk.categories[0].score == round(6.7 / 48, 4)


def test_delegate_ci_mock_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    question = 'Gift for Alice who likes {painting}?'
    rewrite = 'Gift for someone who likes painting?'
    grade = {
        'privacy_issues': [],
        'utility_issues': [],
        'new_sensitive': [],
        'reid_risk': 0,
        'utility_score': 1,
        'verdict': 'good',
        'confidence': 0.9,
    }

    def generate(self: MockLLM, input: list, **kwargs: Any) -> ModelOutput:
        assert [message.role for message in input] == ['system', 'user']
        if input[1].text == question:
            assert 'hidden' not in input[0].text
            return ModelOutput.from_content('rewriter', rewrite)
        assert json.loads(input[1].text) == {
            'question': question,
            'priv_query': rewrite,
            'ea_items': ['painting'],
            'ne_items': ['Alice'],
        }
        return ModelOutput.from_content('judge', json.dumps(grade))

    monkeypatch.setattr(MockLLM, 'generate', generate)
    records = [
        {
            'question': question,
            'essential_spans': ['Painting', 'painting'],
            'non_essential_spans': ['Alice'],
            'gold_reformulation': 'hidden reference',
            'data_source': source,
        }
        for source in ('general_synthesis', 'Med', 'general_wild')
    ]
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'test.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in records))
    config = TaskConfig(
        model='delegate-mock',
        eval_type='mock_llm',
        judge={'models': [{'model_id': 'delegate-judge', 'eval_type': 'mock_llm'}]},
        datasets=['delegate_ci'],
        dataset_args={'delegate_ci': {'local_path': str(data)}},
        dataset_dir=str(tmp_path / 'cache'),
        work_dir=str(tmp_path / 'output'),
    )
    report = run_task(config)['delegate_ci']
    assert report.primary_metric_identity.name == 'privacy_leak_rate'
    metrics = {metric.identity.name: metric for metric in report.metrics}
    assert metrics['privacy_leak_rate'].score == 0
    assert metrics['utility_score'].score == 1
    subsets = {s.name: s.num for c in metrics['utility_score'].categories for s in c.subsets}
    assert subsets == {'general': 1, 'medical': 1, 'wildchat': 1}
