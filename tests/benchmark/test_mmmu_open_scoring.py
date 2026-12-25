"""MMMU open questions are scored like the official MMMU evaluation (eval_open): numbers compare
by value, and a list-valued answer accepts any of its entries."""
import pytest

from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.mmmu import utils as mmmu_utils
from evalscope.config import TaskConfig


def _score(target: str, completion: str, question_type: str = 'open', choices=None) -> float:
    adapter = get_benchmark('mmmu', TaskConfig(model='mock', datasets=['mmmu']))
    state = TaskState(
        model='mock',
        sample=Sample(input='q', target=target, choices=choices, metadata={'question_type': question_type}, id=0),
        output=ModelOutput.from_content('mock', completion),
        completed=True,
    )
    score = adapter.calculate_metrics(state).score
    return score.value[score.main_score_name]


@pytest.mark.parametrize(
    ('target', 'answer', 'expected'),
    [
        ('30.0', '30', 1.0),
        ('9.20', '9.2', 1.0),
        ('2000000', '2,000,000', 1.0),
        ("['Tampa', 'Florida']", 'Tampa', 1.0),
        ("['24/7', '3.429']", '24/7', 1.0),
        ('30.0', '31', 0.0),
        ("['Tampa', 'Florida']", 'Miami', 0.0),
    ],
)
def test_open_question(target, answer, expected):
    assert _score(target, f'Working.\nANSWER: {answer}') == expected


def test_multiple_choice_unchanged():
    choices = ['one', 'two', 'three', 'four']
    assert _score('B', 'ANSWER: B', 'multiple-choice', choices) == 1.0
    assert _score('B', 'ANSWER: C', 'multiple-choice', choices) == 0.0


def _score_capturing_gold(target: str, answer: str, monkeypatch: pytest.MonkeyPatch) -> tuple[float, object]:
    adapter = get_benchmark('mmmu', TaskConfig(model='mock', datasets=['mmmu']))
    state = TaskState(
        model='mock',
        sample=Sample(input='q', target=target, metadata={'question_type': 'open'}, id=0),
        output=ModelOutput.from_content('mock', f'Working.\nANSWER: {answer}'),
        completed=True,
    )
    captured: list[object] = []
    original_eval_open = mmmu_utils.eval_open

    def spy(gold_i: object, pred_i: object) -> bool:
        captured.append(gold_i)
        return original_eval_open(gold_i, pred_i)

    monkeypatch.setattr(mmmu_utils, 'eval_open', spy)
    score = adapter.calculate_metrics(state).score
    assert len(captured) == 1
    return score.value[score.main_score_name], captured[0]


@pytest.mark.parametrize(
    ('target', 'answer', 'expected_gold', 'expected'),
    [
        ("['1', '2']", '1', ['1', '2'], 1.0),
        ("['Tampa', 'Florida']", 'Miami', ['Tampa', 'Florida'], 0.0),
        ('[]', 'anything', [], 0.0),
        ('[0, 1)', '[0, 1)', '[0, 1)', 1.0),
        ('[0, 1]', '[0, 1]', '[0, 1]', 1.0),
        ('[3, 4]', '[3, 4]', '[3, 4]', 1.0),
        ("[1, 'two']", "[1, 'two']", "[1, 'two']", 1.0),
        ('[a, b]', '[a, b]', '[a, b]', 1.0),
        ('[1], 2', '[1], 2', '[1], 2', 1.0),
        ('Paris', 'Paris', 'Paris', 1.0),
    ],
)
def test_open_question_gold_parsing(
    target: str,
    answer: str,
    expected_gold: object,
    expected: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    score, gold = _score_capturing_gold(target, answer, monkeypatch)
    assert gold == expected_gold
    assert score == expected


def test_open_question_bracketed_wrong_answer_scores_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    score, gold = _score_capturing_gold('[0, 1)', '2', monkeypatch)
    assert gold == '[0, 1)'
    assert score == 0.0
