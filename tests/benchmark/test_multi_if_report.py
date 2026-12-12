from pathlib import Path
from unittest.mock import patch

import pytest

from evalscope.api.metric import SampleScore, Score
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.metrics.aggregators import METRIC_WEIGHTS_KEY
from evalscope.report import Report
from evalscope.report.data_frames import get_acc_report_df, get_quality_report_df


def _report(
    tmp_path: Path,
    turns: int,
    primary: str | dict | None = None,
    conversations: tuple[tuple[int, ...], ...] = ((1, 1, 0), (1, 0, 0)),
    *,
    aggregation: str | None = None,
    repeats: int = 1,
) -> Report:
    args = {'extra_params': {'max_turns': turns}}
    if primary is not None:
        args['primary_metric'] = primary
    if aggregation is not None:
        args['aggregation'] = aggregation
    config = TaskConfig(datasets=['multi_if'], dataset_args={'multi_if': args}, repeats=repeats)
    # Pre-scored conversations need no language-specific tokenizers.
    with patch('evalscope.benchmarks.multi_if.multi_if_adapter.check_import'):
        adapter = get_benchmark('multi_if', config)

    scores = []
    for index, strict_scores in enumerate(conversations):
        values = {}
        weights = {}
        for turn, passed in enumerate(strict_scores[:turns], 1):
            for mode in ('strict', 'loose'):
                values[f'turn_{turn}_prompt_level_{mode}'] = passed
                values[f'turn_{turn}_inst_level_{mode}'] = passed
                weights[f'turn_{turn}_inst_level_{mode}'] = turn
        scores.append(
            SampleScore(
                sample_id=index,
                group_id=index // repeats,
                generation_index=index % repeats,
                score=Score(
                    value=values,
                    extracted_prediction=str(strict_scores[:turns][-1]),
                    metadata={METRIC_WEIGHTS_KEY: weights},
                ),
            )
        )
    report = adapter.generate_report({'English': adapter.aggregate_scores(scores)}, 'mock', str(tmp_path))
    path = str(tmp_path / 'multi_if.json')
    report.to_json(path)
    return Report.from_json(path)


@pytest.mark.parametrize('derived', ['pass_at_k', 'vote_at_k', 'pass_hat_k'])
def test_repeated_generations_use_mean_for_comparison(tmp_path: Path, derived: str) -> None:
    report = _report(
        tmp_path, 3, conversations=((1, 1), (1, 0), (1, 0, 0), (1, 1, 1)), aggregation=f'mean_and_{derived}', repeats=2
    )
    assert report.primary_metric_identity.name == 'prompt_level_strict'
    assert report.primary_metric_identity.aggregation == 'mean'
    for frame in (get_acc_report_df([report]), get_quality_report_df([report])):
        assert frame.iloc[0][['Score', 'Num']].to_dict() == {'Score': 0.5, 'Num': 4}
    assert {
        m.identity.dimensions['k']
        for m in report.metrics
        if m.identity.name == 'prompt_level_strict' and m.identity.aggregation == derived
    } == {1, 2}


def test_explicit_pass_at_two_remains_primary(tmp_path: Path) -> None:
    report = _report(
        tmp_path,
        3,
        primary={'name': 'prompt_level_strict', 'aggregation': 'pass_at_k', 'dimensions': {'k': 2}},
        conversations=((1, 1), (1, 0), (1, 0, 0), (1, 1, 1)),
        aggregation='mean_and_pass_at_k',
        repeats=2,
    )
    assert report.primary_metric_identity.aggregation == 'pass_at_k'
    assert report.primary_metric_identity.dimensions == {'k': 2}
    assert report.score == 1.0
    assert report.num == 2


@pytest.mark.parametrize(('turns', 'expected'), [(1, 1.0), (2, 0.5), (3, 0.0)])
def test_comparison_uses_last_completed_turn(tmp_path: Path, turns: int, expected: float) -> None:
    report = _report(tmp_path, turns)
    assert report.score == expected
    assert report.primary_metric_identity.name == 'prompt_level_strict'
    assert len(report.metrics) == 4 * turns + 1
    assert all(metric.semantics.semantic_id == 'quality.accuracy.ratio' for metric in report.metrics)
    for frame in (get_acc_report_df([report]), get_quality_report_df([report])):
        assert frame.iloc[0][['Score', 'Num']].to_dict() == {'Score': expected, 'Num': 2}


def test_explicit_turn_and_instruction_count_survive_reload(tmp_path: Path) -> None:
    report = _report(tmp_path, 3, 'turn_2_inst_level_loose')
    assert report.primary_metric_identity.name == 'turn_2_inst_level_loose'
    assert report.primary_metric_identity.aggregation == 'weighted_mean'
    assert report.score == 0.5
    assert report.num == 4


@pytest.mark.parametrize('second', [(1, 0), (1, 1, 0)])
def test_short_conversations_count_once_in_the_comparison(tmp_path: Path, second: tuple[int, ...]) -> None:
    report = _report(tmp_path, 3, conversations=((0, 1), second))
    assert get_acc_report_df([report]).iloc[0][['Score', 'Num']].to_dict() == {'Score': 0.5, 'Num': 2}
    assert get_quality_report_df([report]).iloc[0]['Score'] == 0.5


def test_mixed_lengths_preserve_instruction_weights_and_explicit_turns(tmp_path: Path) -> None:
    conversations = ((0, 1), (1, 1, 0))
    report = _report(tmp_path, 3, 'inst_level_strict', conversations)
    assert report.primary_metric_identity.aggregation == 'weighted_mean'
    assert report.score == 2 / 5
    assert report.num == 5

    third = _report(tmp_path, 3, 'turn_3_prompt_level_strict', conversations)
    assert third.score == 0.0
    assert third.num == 1
