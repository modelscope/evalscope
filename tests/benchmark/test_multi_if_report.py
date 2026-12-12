from pathlib import Path
from unittest.mock import patch

import pytest

from evalscope.api.metric import SampleScore, Score
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.metrics.aggregators import METRIC_WEIGHTS_KEY
from evalscope.report import Report
from evalscope.report.data_frames import get_acc_report_df, get_quality_report_df


def _report(tmp_path: Path, turns: int, primary: str | None = None) -> Report:
    args = {'extra_params': {'max_turns': turns}}
    if primary is not None:
        args['primary_metric'] = primary
    config = TaskConfig(datasets=['multi_if'], dataset_args={'multi_if': args})
    # Pre-scored conversations need no language-specific tokenizers.
    with patch('evalscope.benchmarks.multi_if.multi_if_adapter.check_import'):
        adapter = get_benchmark('multi_if', config)

    scores = []
    for index, strict_scores in enumerate([(1, 1, 0), (1, 0, 0)]):
        values = {}
        weights = {}
        for turn, passed in enumerate(strict_scores[:turns], 1):
            for mode in ('strict', 'loose'):
                values[f'turn_{turn}_prompt_level_{mode}'] = passed
                values[f'turn_{turn}_inst_level_{mode}'] = passed
                weights[f'turn_{turn}_inst_level_{mode}'] = turn
        scores.append(SampleScore(sample_id=index, score=Score(value=values, metadata={METRIC_WEIGHTS_KEY: weights})))
    report = adapter.generate_report({'English': adapter.aggregate_scores(scores)}, 'mock', str(tmp_path))
    path = str(tmp_path / 'multi_if.json')
    report.to_json(path)
    return Report.from_json(path)


@pytest.mark.parametrize(('turns', 'expected'), [(1, 1.0), (2, 0.5), (3, 0.0)])
def test_comparison_uses_last_configured_turn(tmp_path: Path, turns: int, expected: float) -> None:
    report = _report(tmp_path, turns)
    assert report.score == expected
    assert report.primary_metric_identity.name == f'turn_{turns}_prompt_level_strict'
    assert len(report.metrics) == 4 * turns
    assert all(metric.semantics.semantic_id == 'quality.accuracy.ratio' for metric in report.metrics)
    for frame in (get_acc_report_df([report]), get_quality_report_df([report])):
        assert frame.iloc[0][['Score', 'Num']].to_dict() == {'Score': expected, 'Num': 2}


def test_explicit_turn_and_instruction_count_survive_reload(tmp_path: Path) -> None:
    report = _report(tmp_path, 3, 'turn_2_inst_level_loose')
    assert report.primary_metric_identity.name == 'turn_2_inst_level_loose'
    assert report.primary_metric_identity.aggregation == 'weighted_mean'
    assert report.score == 0.5
    assert report.num == 4


def test_unqualified_instruction_metric_uses_configured_turn(tmp_path: Path) -> None:
    report = _report(tmp_path, 2, 'inst_level_strict')
    assert report.primary_metric_identity.name == 'turn_2_inst_level_strict'
    assert report.num == 4
