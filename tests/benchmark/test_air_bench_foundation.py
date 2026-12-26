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


@pytest.mark.parametrize(
    ('reply', 'choices', 'expected'),
    [
        # The word right after "answer" is not a choice letter (#2330).
        ('The answer depends on the music.', SCENE, ''),
        ('The answer could be a bus or a street.', SCENE, ''),
        ('Answer: Based on the audio, a bus.', SCENE, 'A'),
        ('Answer: a street', SCENE, 'D'),
        # Explicit labels still win, in either case, and over option text.
        ('Answer: D', SCENE, 'D'),
        ('answer: b', SCENE, 'B'),
        ('Answer: c.', SCENE, 'C'),
        ('Answer: B. It sounds like a bus.', SCENE, 'B'),
        ('The answer is (C), not the bus.', SCENE, 'C'),
        # No valid label and no unique option: unparsed.
        ('The answer is unclear from the audio.', SCENE, ''),
    ],
)
def test_foundation_answer_marker(reply: str, choices: dict, expected: str) -> None:
    test_foundation_reply_without_letter(reply, choices, expected)


YES_NO = {'A': 'yes', 'B': 'no', 'C': 'five', 'D': 'three'}
FAKE_REAL = {'A': 'fake', 'B': 'real', 'C': None, 'D': None}
GENRE = {'A': 'Hip-Hop', 'B': 'Classical', 'C': 'Instrumental', 'D': 'Electronic'}


@pytest.mark.parametrize(
    ('reply', 'choices', 'expected'),
    [
        # Saved Qwen2-Audio replies (uniq_id 23685 and 10939): neither chooses an option.
        (
            'Therefore, the answer could be either A (yes) or B (no), depending on the interpretation of the music.',
            YES_NO,
            '',
        ),
        ('The speech does not have the warmth typically associated with Real.', FAKE_REAL, ''),
        # Other alternatives: letters joined by "or"/"and"/"nor", or an option offered next to another reading.
        ('Therefore, the answer is (B) and (C).', SCENE, ''),
        ('My best guess would be A. bus or D. street.', SCENE, ''),
        ('Therefore, neither A nor C is the correct answer.', SCENE, ''),
        ('It may lean towards either electronic or experimental music.', GENRE, ''),
        # An explicit marker still wins over alternatives offered later.
        ('Answer: B, though it could be A or C.', SCENE, 'B'),
        # A single choice is unaffected by a negation or a second letter elsewhere.
        ('B. It sounds like a subway, not A.', SCENE, 'B'),
        ('No.', YES_NO, 'B'),
        ('The speech is real, not fake.', FAKE_REAL, ''),
        ('It is real.', FAKE_REAL, 'B'),
    ],
)
def test_foundation_alternatives_and_negation(reply: str, choices: dict, expected: str) -> None:
    test_foundation_reply_without_letter(reply, choices, expected)


SEGMENTS = {'A': '[5.47, 8.51]', 'B': '[2.24, 3.54]', 'C': '[4.13, 10.0]', 'D': '[5.74, 8.02]'}
VEHICLE = {'A': 'motorcycle', 'B': 'train', 'C': 'highway', 'D': 'bus'}
BLEND = {'A': 'triphop', 'B': 'soul', 'C': 'electronic', 'D': 'newwave'}
ROCK = {'A': 'pop', 'B': 'jazz', 'C': 'folk', 'D': 'rock'}


@pytest.mark.parametrize(
    ('reply', 'choices', 'expected'),
    [
        # Saved Qwen2-Audio replies. 11804: the explicit conclusion wins over the article "A" at the start of a
        # sentence. 16182: a later explicit choice after offered alternatives is read.
        (
            'We refer to Wikipedia articles on natural sounds for help. A man speaks at intervals (5.74,6.29) and '
            '(8.02,8.51).\n\nTherefore, the answer is (D).',
            SEGMENTS,
            'D',
        ),
        (
            'It could be either a car or a motorcycle, so the answer is either A or C. However, it seems more likely '
            'that the answer is A) motorcycle.',
            VEHICLE,
            'A',
        ),
        # 11094, 11579 and 377: the reply lists the options without choosing one.
        ('The segments are:\nA. [1.32, 3.16]\nB. [3.88, 5.52]\nC. [0.03, 1.4]\nD. [2.0, 3.45]', SEGMENTS, ''),
        ('They are timed as follows: A. [1.72, 4.25], B. [3.75, 4.23], C. [5.33, 10.0], D. [2.68, 7.83].', SEGMENTS, ''),
        ('It appears at: A. [4.86, 5.00], B. [5.73, 5.88], C. [0.76, 0.91], and D. [1.65, 2.13].', SEGMENTS, ''),
        # 20378 and 19993: an option named inside a blend or a list is not chosen.
        ('The stylistic genre of this track is a blend of electronic, trip-hop, and new wave.', BLEND, ''),
        ('The genre could be considered a mix of electronic, soundtrack, and ambient music.', BLEND, ''),
        # Explicit selections of different letters, or one offered with an alternative, choose nothing.
        ('The answer is A. On reflection, the answer is C.', SCENE, ''),
        ('The answer is A or C.', SCENE, ''),
        # Controls: a conclusion after the options are discussed, a single named option, a sentence-initial article.
        ('Option A: [2.91, 3.42] does not fit. Option C: [4.13, 10.0] fits. Therefore, the correct answer is C.', SEGMENTS, 'C'),
        ('The genre could be classified as rock, since it has heavy guitar riffs and a strong backbeat.', ROCK, 'D'),
        ('A street musician is playing.', SCENE, 'D'),
    ],
)
def test_foundation_explicit_selection_lists_and_blends(reply: str, choices: dict, expected: str) -> None:
    test_foundation_reply_without_letter(reply, choices, expected)
