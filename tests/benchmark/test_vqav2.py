# Copyright (c) Alibaba, Inc. and its affiliates.
"""VQAv2 accuracy must match the official VQA evaluation (GT-Vision-Lab/VQA vqaEval.py)."""
import json
from typing import Any

import pytest

from evalscope.api.benchmark import DataAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig


def _adapter() -> DataAdapter:
    return get_benchmark('vqav2', TaskConfig(datasets=['vqav2']))


def _vqa_score(prediction: str, answers: list) -> float:
    state = TaskState(
        model='mock',
        sample=Sample(input='q', target='', metadata={'answers': answers}),
        output=ModelOutput.from_content('mock', f'ANSWER: {prediction}'),
        completed=True,
    )
    return _adapter().calculate_metrics(state).score.value['vqa_score']


@pytest.mark.parametrize(
    ('matches', 'expected'),
    [(0, 0.0), (1, 0.3), (2, 0.6), (3, 0.9)] + [(matches, 1.0) for matches in range(4, 11)],
)
def test_vqa_score_averages_over_leave_one_out_annotator_sets(matches: int, expected: float) -> None:
    answers = ['2'] * matches + ['three'] * (10 - matches)
    assert _vqa_score('2', answers) == pytest.approx(expected)


@pytest.mark.parametrize(
    'record',
    [
        {'multiple_choice_answer': 'two'},
        {'answer': 'two'},
        {'answers': 'two'},
        {'answers': ['two']},
        {'answers': [{'answer': 'two'}]},
        {'answers': [], 'multiple_choice_answer': 'two'},
    ],
)
@pytest.mark.parametrize(('prediction', 'expected'), [('2', 1 / 3), ('3', 0.0)])
def test_single_reference_preserves_legacy_soft_score(
    record: dict[str, Any], prediction: str, expected: float
) -> None:
    adapter = _adapter()
    sample = adapter.record_to_sample({'question': 'How many?', **record})
    state = TaskState(
        model='mock',
        sample=sample,
        output=ModelOutput.from_content('mock', f'ANSWER: {prediction}'),
        completed=True,
    )
    score = adapter.calculate_metrics(state).score

    assert score.value['vqa_score'] == pytest.approx(expected)
    assert score.value['exact_match'] == float(prediction == '2')


@pytest.mark.parametrize(
    ('prediction', 'answers'),
    [('2', []), ('', ['two'] * 10), ('', ['two']), ('the', ['two'])],
)
def test_missing_answers_or_empty_normalized_prediction_score_zero(prediction: str, answers: list[str]) -> None:
    assert _vqa_score(prediction, answers) == 0.0


def test_numeric_annotations_keep_the_leave_one_out_denominator() -> None:
    answers = [0, {'answer': 0, 'text': 'wrong'}, {'text': 0}, 2, 1.5] + ['other'] * 5
    adapter = _adapter()
    sample = adapter.record_to_sample({'question': 'How many?', 'answers': answers})
    expected = ['0', '0', '0', '2', '1.5'] + ['other'] * 5
    assert sample.metadata['answers'] == expected
    assert json.loads(sample.target) == expected

    state = TaskState(
        model='mock',
        sample=sample,
        output=ModelOutput.from_content('mock', 'ANSWER: 0'),
        completed=True,
    )
    scores = adapter.calculate_metrics(state).score.value
    assert scores['vqa_score'] == pytest.approx(0.9)
    assert scores['exact_match'] == 1.0


@pytest.mark.parametrize(
    'record, expected',
    [
        ({'multiple_choice_answer': 0, 'answer': 'wrong'}, ['0']),
        ({'multiple_choice_answer': '', 'answer': 0}, ['0']),
        ({'answers': [{'answer': '', 'text': 'fallback'}, None, {}, ' ']}, ['fallback']),
        ({'answers': [{'answer': ' ', 'text': 0}]}, ['0']),
        ({'answers': [None, {}, {'answer': None}]}, []),
        ({'answers': [float('nan'), False, 2]}, ['2']),
    ],
)
def test_numeric_answer_fallbacks(record: dict[str, Any], expected: list[str]) -> None:
    sample = _adapter().record_to_sample({'question': 'How many?', **record})
    assert sample.metadata['answers'] == expected


def test_evaluation_version_bumped_for_scoring_change() -> None:
    assert _adapter()._benchmark_meta.evaluation_version == 'v1.4'


@pytest.mark.parametrize(('prediction', 'answers', 'expected'), [
    ('red & white', ['white and red'] + ['red and white'] * 6 + ['red & white'] * 2 + ['red white'], 0.6),
    ('dont know', ["don't know"] * 4 + ['unknown'] * 6, 1.0),
    ('3 14', ['3.14'] * 4 + ['other'] * 6, 0.0),
    ('3.14.', ['3.14'] * 4 + ['other'] * 6, 1.0),
    ('1000', ['1,000'] * 3 + ['other'] * 7, 0.9),
    ('the two cats', ['2 cats'] * 3 + ['other'] * 7, 0.9),
    ('2', ['two'] * 10, 0.0),
    ('two', ['two '] * 5 + ['two'] * 5, 1.0),
])
def test_official_answer_comparison(prediction: str, answers: list[str], expected: float) -> None:
    assert _vqa_score(prediction, answers) == pytest.approx(expected)


@pytest.mark.parametrize(
    'answer_line', ['ANSWER: yes', '**ANSWER: yes**', '**ANSWER:** yes', '**Answer**: yes', 'ANSWER: **yes**']
)
def test_bold_answer_line_scores_like_a_plain_one(answer_line: str) -> None:
    adapter = _adapter()
    completion = f'There is a dog on the sofa.\n{answer_line}'
    state = TaskState(
        model='mock',
        sample=Sample(input='q', target='', metadata={'answers': ['yes'] * 10}),
        output=ModelOutput.from_content('mock', completion),
        completed=True,
    )
    score = adapter.calculate_metrics(state).score
    assert score.extracted_prediction == 'yes'
    assert score.value == {'vqa_score': 1.0, 'exact_match': 1.0}


@pytest.mark.parametrize('last_line', ['ANSWER:', 'ANSWER: [ANSWER]'])
def test_empty_or_placeholder_final_answer_line_falls_back_to_the_real_one(last_line: str) -> None:
    state = TaskState(
        model='mock',
        sample=Sample(input='q', target='', metadata={'answers': ['yes'] * 10}),
        output=ModelOutput.from_content('mock', f'ANSWER: yes\n{last_line}'),
        completed=True,
    )
    score = _adapter().calculate_metrics(state).score
    assert score.extracted_prediction == 'yes'
    assert score.value == {'vqa_score': 1.0, 'exact_match': 1.0}
