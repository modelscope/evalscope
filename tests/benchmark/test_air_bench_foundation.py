"""Foundation gold answers can be option text with meaningful punctuation or a letter."""

import pytest

from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.air_bench.air_bench_foundation_adapter import AIRBenchFoundationAdapter
from evalscope.config import TaskConfig


@pytest.mark.parametrize(
    ('gold', 'choices', 'expected'),
    [
        ('i. b. m.', ('how', 'i. b. m.', '@companyname', 'consumer service'), 'B'),
        ('Elevator.', ('Elevator', 'Elevator.', 'aircraft', 'metro'), 'B'),
        ('Elevator.', ('train', 'Elevator.', 'Elevator.', None), 'B'),
        (' b. ', ('train', 'elevator', None, None), 'B'),
        (' elevator. ', ('train', 'elevator', None, None), 'B'),
        ('missing', ('train', 'elevator', None, None), ''),
    ],
)
def test_foundation_gold_option(gold: str, choices: tuple[str | None, ...], expected: str) -> None:
    assert AIRBenchFoundationAdapter._answer_to_letter(gold, choices) == expected


SCENE = {'A': 'bus', 'B': 'subway', 'C': 'subway station', 'D': 'street'}


@pytest.mark.parametrize(
    ('reply', 'choices', 'expected'),
    [
        ('Answer: D', SCENE, 'D'),
        ('B', SCENE, 'B'),
        ('The sounds typically occur on a street.', SCENE, 'D'),
        ('bus', SCENE, 'A'),
        ('Based on the audio, a bus.', SCENE, 'A'),
        ('subway station', SCENE, 'C'),
        ('Not the subway station, the subway.', SCENE, ''),
        ('b', SCENE, 'B'),
        ('(c)', SCENE, 'C'),
        ('d.', SCENE, 'D'),
        ('b) the subway', SCENE, 'B'),
        ('a.k.a. the subway station', SCENE, 'C'),
        ('a street', SCENE, 'D'),
        ('Either a bus or a subway.', SCENE, ''),
        ('The sounds come from a busy road.', SCENE, ''),
        ('The speaker is male.', {'A': 'female', 'B': 'male', 'C': None, 'D': None}, 'B'),
        ('elevator', {'A': 'train', 'B': 'Elevator.', 'C': 'aircraft', 'D': None}, 'B'),
        ('It occurs at [1.28, 3.18].', {'A': '[1.28, 3.18]', 'B': '[0.5, 1.0]', 'C': '[2.0, 2.4]', 'D': '[1.28, 3.18]'}, ''),
    ],
)
def test_foundation_reply_without_letter(reply: str, choices: dict, expected: str) -> None:
    adapter = get_benchmark('air_bench_foundation', TaskConfig(model='mock', datasets=['air_bench_foundation']))
    target = expected or 'D'
    state = TaskState(
        model='mock',
        sample=Sample(input='q', target=target, metadata={'choices': choices}),
        output=ModelOutput.from_content('mock', reply),
        completed=True,
    )
    score = adapter.calculate_metrics(state).score
    assert score.extracted_prediction == expected
    assert score.value == {'acc': 1.0 if expected else 0.0}
    assert score.metadata['parsed'] is bool(expected)
