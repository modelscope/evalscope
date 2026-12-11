import json
from typing import Any

import pytest

from evalscope.api.metric import SampleScore
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.simple_qa.simple_qa_adapter import SimpleQAAdapter
from evalscope.config import TaskConfig
from evalscope.report import Report
from tests.api.judge.helpers import ScriptedJudge, make_state


def _adapter(**dataset_args: Any) -> SimpleQAAdapter:
    return get_benchmark('simple_qa', TaskConfig(
        model='mock', datasets=['simple_qa'], dataset_args={'simple_qa': dataset_args},
        judge={'strategy': 'llm', 'models': [{'model_id': 'scripted'}]},
    ))


def _reviews(adapter: SimpleQAAdapter, votes: str) -> list[SampleScore]:
    adapter.llm_judge = ScriptedJudge([json.dumps({'verdict': v}) if v in 'ABC' else 'ungraded' for v in votes])
    return [adapter.calculate_metrics(make_state('A prediction', 'A reference')) for _ in votes]


@pytest.mark.parametrize(('votes', 'precision', 'f1', 'valid'), [
    ('AAAAABBBBB', 0.5, 0.5, 10), ('AAAACCCCCC', 1, 4 / 7, 10), ('CCC', 0, 0, 3),
    ('BBB', 0, 0, 3), ('ABCCCCC?', 0.5, 2 / 9, 7),
])
def test_derived_scores_use_full_precision_valid_judgments(votes: str, precision: float, f1: float, valid: int) -> None:
    adapter = _adapter()
    scores = adapter.aggregate_scores(_reviews(adapter, votes))
    metrics = {a.metric_name: a for a in scores}
    assert metrics['accuracy_given_attempted'].score == pytest.approx(precision, abs=1e-12)
    assert metrics['f1'].score == pytest.approx(f1, abs=1e-12)
    assert metrics['f1'].num == valid
    assert metrics['is_correct'].num == valid
    assert {a.aggregation for a in scores if a.metric_name in ('accuracy_given_attempted', 'f1')} == {'official'}
    assert adapter._on_generate_report({'default': scores}, 'mock').primary_metric_identity.name == 'is_correct'


def test_official_report_pools_counts_across_unequal_subsets() -> None:
    adapter = _adapter(primary_metric={'name': 'f1', 'aggregation': 'official'})
    adapter.category_map.update({'one': ['x'], 'two': ['x'], 'three': ['y']})
    scores = {k: adapter.aggregate_scores(_reviews(adapter, v)) for k, v in
              {'one': 'A', 'two': 'BCC', 'three': 'CC'}.items()}
    report = Report.model_validate_json(adapter._on_generate_report(scores, 'mock').model_dump_json())
    metrics = {m.identity.name: m for m in report.metrics}
    assert report.score == 0.25  # 2 correct-count units / (6 valid + 2 attempted)
    assert metrics['accuracy_given_attempted'].score == 0.5
    category = next(c for c in metrics['f1'].categories if c.name == ('x',))
    assert category.score == pytest.approx(1 / 3, abs=0.00005)
    assert report.num == 6


def test_all_failed_judgments_produce_no_derived_scores() -> None:
    adapter = _adapter()
    assert adapter.aggregate_scores(_reviews(adapter, '?')) == []


def test_explicit_metric_list_selects_official_f1() -> None:
    adapter = _adapter(metric_list=['is_correct', 'f1'], primary_metric='f1')
    scores = adapter.aggregate_scores(_reviews(adapter, 'ABCC'))
    assert {a.metric_name for a in scores if a.aggregation == 'official'} == {'f1'}
    assert adapter._on_generate_report({'default': scores}, 'mock').score == pytest.approx(0.3333)
