"""Offline regression tests for the CMMMU multiple-choice answer parser."""

import pytest

from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.cmmmu.cmmmu_adapter import CMMMUAdapter
from evalscope.benchmarks.cmmmu.utils import get_multi_choice_prediction
from evalscope.config import TaskConfig

CHOICES = ['A', 'B', 'C', 'D']
INDEX2ANS = {'A': '甲', 'B': '乙', 'C': '丙', 'D': '丁'}


def _make_adapter() -> CMMMUAdapter:
    return get_benchmark('cmmmu', TaskConfig(datasets=['cmmmu']))


def _state(completion: str, metadata: dict) -> TaskState:
    return TaskState(
        model='mock',
        sample=Sample(input='question', target=metadata['answer'], metadata=metadata),
        output=ModelOutput.from_content('mock', completion),
        completed=True,
    )


def _choice_state(completion: str, answer: str = 'B') -> TaskState:
    return _state(
        completion,
        {
            'type': '选择',
            'option1': '甲',
            'option2': '乙',
            'option3': '丙',
            'option4': '丁',
            'answer': answer,
        },
    )


@pytest.mark.parametrize(
    ('response', 'expected'),
    [
        ('ANSWER: B', 'B'),
        ('ANSWER: A', 'A'),
        ('ANSWER: B.', 'B'),
        ('The answer is B', 'B'),
        ('答案：B', 'B'),
        ('答案B', 'B'),
        ('选择B项', 'B'),
        ('B', 'B'),
        (' B ', 'B'),
        ('B. 乙', 'B'),
        ('(B)', 'B'),
        ('**B**', 'B'),
        ('ANSWER: **B**', 'B'),
        ('乙', 'B'),
    ],
)
def test_standalone_bare_choice_labels(response: str, expected: str) -> None:
    assert get_multi_choice_prediction(response, CHOICES, INDEX2ANS) == expected


@pytest.mark.parametrize(
    'response',
    [
        '',
        '   ',
        'I do not know',
        '无法确定',
        'ANSWER: E',
        'Z',
        'answer: b',
        'the answer is b',
        '答案：Ｂ',
        'OptionB',
    ],
)
def test_unparseable_response_is_empty_and_deterministic(
    response: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_random(*args: object, **kwargs: object) -> None:
        raise AssertionError('random fallback must not be used')

    monkeypatch.setattr('evalscope.benchmarks.cmmmu.utils.random.choice', fail_random)
    assert get_multi_choice_prediction(response, CHOICES, INDEX2ANS) == ''


@pytest.mark.parametrize(
    ('response', 'expected'),
    [
        ('AB', 'AB'),
        ('ANSWER: AB', 'AB'),
        ('A, B', 'AB'),
        ('(A, B)', 'AB'),
        ('答案：AB', 'AB'),
        ('答案：A、B', 'AB'),
        ('A and B', 'AB'),
    ],
)
def test_multiple_choice_labels_still_supported(response: str, expected: str) -> None:
    assert get_multi_choice_prediction(response, CHOICES, INDEX2ANS) == expected


def test_adapter_scores_answer_marker_choice() -> None:
    adapter = _make_adapter()
    score = adapter.calculate_metrics(_choice_state('ANSWER: B')).score
    assert score.extracted_prediction == 'B'
    assert score.value == {'acc': 1}


def test_adapter_scores_multiple_choice_answer() -> None:
    adapter = _make_adapter()
    score = adapter.calculate_metrics(_choice_state('A, B', answer='AB')).score
    assert score.extracted_prediction == 'AB'
    assert score.value == {'acc': 1}


def test_true_false_and_fill_blank_unchanged() -> None:
    adapter = _make_adapter()

    true_score = adapter.calculate_metrics(_state('该说法正确', {'type': '判断', 'answer': '对'})).score
    assert true_score.value == {'acc': 1}

    false_score = adapter.calculate_metrics(_state('该说法错误', {'type': '判断', 'answer': '错'})).score
    assert false_score.value == {'acc': 1}

    blank_score = adapter.calculate_metrics(_state('计算结果为12', {'type': '填空', 'answer': '12'})).score
    assert blank_score.value == {'acc': 1}


def test_evaluation_version_bumped() -> None:
    assert _make_adapter().benchmark_meta.evaluation_version == 'v1.2'
