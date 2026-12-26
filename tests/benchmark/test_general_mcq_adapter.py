"""general_mcq reads option values from JSONL rows that keep numbers as numbers."""
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evalscope.api.evaluator import TaskState
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.utils.multi_choices import MultipleChoiceTemplate


def _adapter(**dataset_args):
    return get_benchmark(
        'general_mcq',
        TaskConfig(model='mock', datasets=['general_mcq'], dataset_args={'general_mcq': dataset_args}),
    )


def test_numeric_options_are_rendered_as_text():
    sample = _adapter().record_to_sample(
        {'id': 1, 'question': 'What is 2 + 2?', 'A': 3, 'B': 4, 'C': 4.5, 'D': 0, 'answer': 'B'}
    )
    assert sample.choices == ['3', '4', '4.5', '0']
    assert sample.target == 'B'


def test_string_options_are_unchanged():
    sample = _adapter().record_to_sample({'question': 'Pick one', 'A': 'x', 'B': 'y', 'answer': 'A'})
    assert sample.choices == ['x', 'y']


def test_binary_options_are_still_decoded_as_utf8():
    """Parquet binary columns arrive as bytes; they keep loading as decoded text, not as "b'...'"."""
    sample = _adapter().record_to_sample({'question': 'Pick one', 'A': 'café'.encode(), 'B': 7, 'answer': 'A'})
    assert sample.choices == ['café', '7']


@pytest.mark.parametrize('missing', [None, float('nan')])
def test_missing_option_values_are_not_rendered_as_text(missing):
    with pytest.raises(ValidationError):
        _adapter().record_to_sample({'question': 'Pick one', 'A': 1, 'B': 2, 'C': missing, 'answer': 'A'})


def test_jsonl_with_numeric_options_loads(tmp_path: Path):
    rows = [
        {'id': 1, 'question': 'What is 2 + 2?', 'A': 3, 'B': 4, 'C': 5, 'D': 6, 'answer': 'B'},
        {'id': 2, 'question': 'What is 0.5 * 4?', 'A': 2.0, 'B': 1.5, 'C': 'four', 'D': 0.5, 'answer': 'A'},
    ]
    (tmp_path / 'math_val.jsonl').write_text('\n'.join(json.dumps(row) for row in rows) + '\n', encoding='utf-8')

    dataset = _adapter(local_path=str(tmp_path), subset_list=['math'], few_shot_num=0).load_dataset()['math']

    assert [sample.choices for sample in dataset] == [['3', '4', '5', '6'], ['2.0', '1.5', 'four', '0.5']]
    assert 'B) 4' in dataset[0].input[-1].content


def test_jsonl_distinguishes_boolean_options_from_numbers(tmp_path: Path) -> None:
    path = tmp_path / 'binary_val.jsonl'
    path.write_text('{"question": "Pick one", "A": 1, "B": 0, "answer": "A"}\n', encoding='utf-8')
    dataset = _adapter(local_path=str(tmp_path), subset_list=['binary']).load_dataset()['binary']
    assert dataset[0].choices == ['1', '0']

    path.write_text('{"question": "Pick one", "A": true, "B": false, "answer": "A"}\n', encoding='utf-8')
    with pytest.raises(ValidationError) as exc:
        _adapter(local_path=str(tmp_path), subset_list=['binary']).load_dataset()
    assert [error['loc'] for error in exc.value.errors()] == [('choices', 0), ('choices', 1)]


@pytest.mark.parametrize('multiple', [False, True])
@pytest.mark.parametrize(
    ('reply', 'expected'),
    [
        ('ANSWER: B, a valid option', 1),
        ('答案：B', 1),
        ('ANSWER: b', 1),
        ('答案：b', 1),
        ('**Answer**: b', 1),
        ('**Answer: b**', 1),
        ('**Answer:** b', 1),
        ('**答案：** b', 1),
        ('ANSWER: A\n  **Answer:** b.', 1),
        ('**Answer:** B, d', 0),
        ('**答案：** B，d', 0),
        ('**Answer:** b, a valid option', 0),
        ('***Answer:** b', 0),
        ('ANSWER: D\nRejected **answer:** b', 0),
        ('答案：B\n错误的**答案：** d', 1),
        ('ANSWER: A\nANSWER: b', 1),
        ('b', 1),
        (r'ANSWER: $\boxed{b}$', 1),
        ('ANSWER: [b]', 1),
        ('ANSWER: (b) 300', 1),
        ('答案：（b）36 千克', 1),
        ('ANSWER: b, a valid option', 0),
        ('ANSWER: b, D', 0),
        ('答案：B，d', 0),
        ('答案：b，D', 0),
        ('ANSWER: *b*', 1),
        ('ANSWER: *b', 0),
        ('ANSWER: ***b**', 0),
        ('ANSWER: **b**', 1),
        ('ANSWER: **b', 0),
        ('答案：b**', 0),
        ('ANSWER: **(b)** and **(d)**', 0),
        ('答案：（b）\n、（d）', 0),
        ('答案：（b）36 千克不是答案', 0),
        ('答案：（b）36 千克、（d）', 0),
        ('ANSWER: (b), [AC]', 0),
        ('ANSWER: (b) & (CD)', 0),
        ('ANSWER: (b]', 0),
        ('ANSWER: [b)', 0),
        ('答案：b}', 0),
        ('答案：（b】', 0),
        (r'ANSWER: $\boxed{b}', 0),
    ],
)
def test_closed_labels_with_one_correct_option(reply, expected, multiple):
    assert _score(reply, ['B'] if multiple else 'B') == expected


@pytest.mark.parametrize(
    ('reply', 'target', 'expected'),
    [
        ('ANSWER: b, d', ['B', 'D'], 1),
        ('**Answer:** B, d', ['B', 'D'], 1),
        ('**答案：** B，d', ['B', 'D'], 1),
        ('答案：b，D', ['B', 'D'], 1),
        ('答案：B，d', ['B', 'D'], 1),
        ('ANSWER: [B,d]', ['B', 'D'], 1),
        ('ANSWER: b, a valid option', ['A', 'B'], 0),
        ('ANSWER: bad', ['A', 'B', 'D'], 0),
    ],
)
def test_lowercase_lists_are_scored_as_a_whole(reply, target, expected):
    assert _score(reply, target) == expected


def _score(reply, target):
    multiple = isinstance(target, list)
    args: dict = {'extra_params': {'multiple_correct': multiple}}
    if 'ANSWER' in reply.upper():
        args['prompt_template'] = (
            MultipleChoiceTemplate.MULTIPLE_ANSWER if multiple else MultipleChoiceTemplate.SINGLE_ANSWER
        )
    adapter = _adapter(**args)
    sample = adapter.record_to_sample(
        {'question': 'Pick', 'A': 'one', 'B': 'two', 'C': 'three', 'D': 'four', 'answer': target}
    )
    state = TaskState(
        model='mock', sample=sample, output=ModelOutput.from_content(model='mock', content=reply), completed=True
    )
    return adapter.calculate_metrics(state).score.main_value
