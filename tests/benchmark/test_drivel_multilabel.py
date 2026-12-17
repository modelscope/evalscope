# Copyright (c) Alibaba, Inc. and its affiliates.
"""Regression tests for reading the label list of a Drivelology multi-label answer."""
import json
from pathlib import Path

import pytest

from evalscope.api.dataset import LocalDataLoader
from evalscope.api.evaluator import TaskState
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig


def _adapter():
    return get_benchmark('drivel_multilabel', TaskConfig(datasets=['drivel_multilabel']))


def _score(reply: str):
    adapter = _adapter()
    sample = adapter.record_to_sample({'text': 'I am not lazy, I am on energy-saving mode.', 'label': ['inversion', 'paradox']})
    state = TaskState(model='mock', sample=sample, output=ModelOutput.from_content('mock', reply), completed=True)
    return adapter.calculate_metrics(state).score


@pytest.mark.parametrize(
    'reply', ['ANSWER: AD', 'ANSWER: A, D', 'ANSWER: A,D', 'ANSWER: A and D', 'Answer: AD', '**ANSWER:** A, D']
)
def test_listed_labels_are_all_read(reply: str) -> None:
    """The prompt lists the letters as 'A,B,C,D,E'; a reply listing labels that way must keep every label."""
    score = _score(reply)
    assert score.extracted_prediction == 'AD'
    assert score.value['exact_match'] == 1.0
    assert score.value['f1'] == 1.0


def test_unanswered_reply_scores_zero() -> None:
    score = _score('These are inversion and paradox.')
    assert score.extracted_prediction == ''
    assert score.value['f1'] == 0.0


@pytest.mark.parametrize('value', [0, 1, 7, 'true', None, 1.0])
def test_shuffle_choices_requires_a_boolean(value: object) -> None:
    config = TaskConfig(datasets=['drivel_multilabel'], dataset_args={'drivel_multilabel': {'shuffle_choices': value}})
    with pytest.raises(ValueError, match='shuffle_choices.*boolean.*top-level seed'):
        get_benchmark('drivel_multilabel', config)


@pytest.mark.parametrize('labels', [['inversion'], ['inversion', 'paradox']])
@pytest.mark.parametrize(('shuffle', 'seed'), [(False, 42), (True, 42), (True, 0)])
def test_shuffle_keeps_visible_answers_and_category_scores_aligned(
    tmp_path: Path, labels: list[str], shuffle: bool, seed: int
) -> None:
    path = tmp_path / 'test.jsonl'
    path.write_text(json.dumps({'text': 'Example', 'label': labels}))
    config = TaskConfig(
        datasets=['drivel_multilabel'],
        dataset_args={'drivel_multilabel': {'local_path': str(path), 'shuffle_choices': shuffle}},
        seed=seed,
    )
    adapter = get_benchmark('drivel_multilabel', config)
    sample = adapter.load_subset('multi-label-classification', LocalDataLoader)[0]
    lines = sample.input[-1].text.splitlines()[-5:]
    assert lines == [f'{letter}) {choice}' for letter, choice in zip('ABCDE', sample.choices)]
    if not shuffle:
        assert sample.target == ('A' if len(labels) == 1 else 'AD')
        assert lines[0] == 'A) A. inversion'
    else:
        order = [line.split()[-1] for line in lines]
        assert sorted(order) == sorted(adapter.categories)
        assert order != adapter.categories

    # Answer from the displayed options, independently of the stored target.
    answer = ''.join(line[0] for line in lines if line.split()[-1] in labels)
    assert sample.target == sample.metadata['target_letters'] == answer
    state = TaskState(
        model='mock', sample=sample, output=ModelOutput.from_content('mock', f'ANSWER: {answer}'), completed=True
    )
    result = adapter.calculate_metrics(state)
    assert result.score.value['exact_match'] == 1.0
    assert result.score.value['f1'] == 1.0
    categories = result.score.metadata['category_data']
    assert {name for name, counts in categories.items() if counts['tp']} == set(labels)

    wrong = next(line[0] for line in lines if line.endswith('wordplay'))
    state = TaskState(
        model='mock', sample=sample, output=ModelOutput.from_content('mock', f'ANSWER: {wrong}'), completed=True
    )
    score = adapter.calculate_metrics(state).score
    assert score.value['f1'] == 0.0
    assert score.metadata['category_data']['wordplay']['fp'] == 1
    assert score.metadata['category_data']['inversion']['fn'] == 1


def test_evaluation_version_bumped_for_choice_mapping() -> None:
    assert _adapter()._benchmark_meta.evaluation_version == 'v1.2'
