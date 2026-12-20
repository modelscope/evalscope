"""AIR-Bench Foundation gold mapping and answer extraction."""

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


@pytest.mark.parametrize(
    ('reply', 'expected'),
    [
        ('Answer: Based on the voice, A.', 'A'),
        ('The answer depends on pitch; I pick A.', 'A'),
        ('My answer: clearly A.', 'A'),
        ('Answer: Clearly, A', 'A'),
        ('answer - definitely option B', 'B'),
        ('Answer: a because B is wrong.', 'A'),
        ('Answer: a - the dog is barking', 'A'),
        ('Answer: a (the dog is barking)', 'A'),
        ('Answer: Since c is wrong, B.', 'B'),
        ('Answer: Since C is incorrect, B.', 'B'),
        ('Answer: Since c is wrong, b.', 'B'),
        ('Answer: c is wrong.', ''),
        ('Answer: B, A is wrong.', 'B'),
        ('Answer: B, c is incorrect.', 'B'),
        ('Answer: B or C, A is wrong.', ''),
        ('Option a is not correct, but B is.', 'B'),
        ('Answer: B, A is not right.', 'B'),
        ('Answer: B, A, and C are wrong.', ''),
        ('Answer: A and C are incorrect, so B.', 'B'),
        ('Answer: A, B, and C are wrong, so D.', 'D'),
        ('Answer: B, A and C are wrong, so D.', 'D'),
        ('Answer: B or C, A and D are wrong.', ''),
        ('Answer: B, A dog is barking.', 'B'),
        ('Answer: B, A large dog is barking.', 'B'),
        ('The answer is C, A very loud bell is ringing.', 'C'),
        ('Answer: B, A or neither is correct.', ''),
        ('Answer: B, A if the dog is barking.', ''),
        ('Answer: B, A depending on which speaker is talking.', ''),
        ('Answer: B, A both seem plausible but only one is correct.', ''),
        ('Answer: B, A', ''),
        ('Answer: B, A or C', ''),
        ('Answer: B, A and C are likely.', ''),
        ('Answer: B, A both seem reasonable.', ''),
        ('Answer: B, A could also be right.', ''),
        ('B\nThe answer is a dog barking.', 'B'),
        ('Answer: Option b is plausible, but A fits better.', 'A'),
        ('Answer: Option b, however, A is correct.', 'A'),
        ('Answer: Option b, C', ''),
        ('Answer: Option b, not A.', 'B'),
        ('Answer: B or c, however, A also fits.', ''),
        ('Answer: A, b, however, C is the right choice.', ''),
        ('Answer: I compared the options,\nB.', 'B'),
        ('Answer: I compared the options,\nB or C.', ''),
        ('Answer: B or C.\nD.', ''),
        ('D.\nANSWER: Cannot determine.', ''),
        ('Answer: B\nA dog is barking.', 'B'),
        ('Answer: Option b is plausible.', ''),
        ('Answer: option b or C', ''),
        ('B\nANSWER: a dog barking.', ''),
        ('A was my first guess. The answer is b.', 'B'),
        ('b\nThe answer is a dog barking.', 'B'),
        ('Answer: b is the answer, not A.', 'B'),
        ('Answer: B or c are likely.', ''),
        ('Answer: b c', ''),
        ('$b$', 'B'),
        ('Answer: The correct option is D because A, B, and C are wrong.', 'D'),
        ('The answer is a dog. ANSWER: B', 'B'),
        ('A is wrong. answer:B', 'B'),
        ('_Answer: B_', 'B'),
        ('Answer: A\nCorrection.\nANSWER: (b)', 'B'),
        ('ANSWER: B\nANSWER: Cannot determine.', ''),
        ('Answer: B2', ''),
        ('Answer: a dog', ''),
        ('Answer: A or B', ''),
        ('A and b', ''),
        ('Answer: B, c', ''),
        ('Answer: B, a dog barking.', 'B'),
        ('b, a', ''),
        ('B is my answer because D is wrong.', 'B'),
        ('A red sports car. My answer is B.', 'B'),
        ('a or b', ''),
        ('Answer: The correct option is d because C is wrong.', 'D'),
        ('b, c', ''),
        ('because of the chair is too hot.', ''),
        ('B', 'B'),
        ('**C**', 'C'),
        ('b, not C', 'B'),
        ('a because B is wrong.', 'A'),
    ],
)
def test_foundation_choice_scoring(reply: str, expected: str) -> None:
    adapter = get_benchmark('air_bench_foundation', TaskConfig(model='mock'))
    state = TaskState(
        model='mock',
        sample=Sample(input='Which sound?', target='B'),
        completed=True,
        output=ModelOutput.from_content('mock', reply),
    )
    score = adapter.calculate_metrics(state).score
    assert score.extracted_prediction == expected
    assert score.value['acc'] == float(expected == 'B')
