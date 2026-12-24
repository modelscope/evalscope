"""general_mcq reads option values from JSONL rows that keep numbers as numbers."""
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig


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


def _score_general_mcq(
    completion: str,
    target: str | list[str],
    *,
    multiple_correct: bool = False,
    prompt_template: str | None = None,
) -> float:
    from evalscope.api.evaluator import TaskState
    from evalscope.api.model import ModelOutput

    dataset_args: dict = {'extra_params': {'multiple_correct': multiple_correct}}
    if prompt_template is not None:
        dataset_args['prompt_template'] = prompt_template
    adapter = _adapter(**dataset_args)
    sample = adapter.record_to_sample(
        {
            'id': 1,
            'question': 'Pick the right option.',
            'A': 'one',
            'B': 'two',
            'C': 'three',
            'D': 'four',
            'answer': target,
        }
    )
    state = TaskState(
        model='mock',
        sample=sample,
        output=ModelOutput.from_content(model='mock', content=completion),
        completed=True,
    )
    return adapter.calculate_metrics(state).score.main_value


@pytest.mark.parametrize(
    ('completion', 'expected_score'),
    [
        # Uppercase controls
        ('答案：B', 1.0),
        ('答案：（B）', 1.0),
        ('答案：B，D', 0.0),
        # Unambiguous lowercase
        ('答案：b', 1.0),
        ('答案：b。', 1.0),
        ('答案：**b**', 1.0),
        ('答案：（b）', 1.0),
        ('答案：（b）36 千克', 1.0),
        ('b', 1.0),
        # Multi-label and prose counterexamples
        ('答案：b，D', 0.0),
        ('答案：（b）、（d）', 0.0),
        ('答案：（b），D', 0.0),
        ('答案：**（b）**、**（d）**', 0.0),
        ('答案：（b）或（d）', 0.0),
        ('答案：（b）或 D', 0.0),
        ('答案：bad', 0.0),
        ('答案：(bad)', 0.0),
    ],
)
def test_general_mcq_single_choice_lowercase_and_controls(completion: str, expected_score: float) -> None:
    assert _score_general_mcq(completion, 'B', multiple_correct=False) == expected_score


@pytest.mark.parametrize(
    ('completion', 'expected_score'),
    [
        # Uppercase controls
        ('ANSWER: B', 1.0),
        ('ANSWER: B, a valid option', 1.0),
        ('ANSWER: B, D', 0.0),
        # Unambiguous lowercase
        ('ANSWER: b', 1.0),
        ('ANSWER: (b)', 1.0),
        ('ANSWER: (b) 300', 1.0),
        ('ANSWER: $\\boxed{b}$', 1.0),
        # Multi-label and prose counterexamples
        ('ANSWER: b, D', 0.0),
        ('ANSWER: (b), (d)', 0.0),
        ('ANSWER: [b] and [D]', 0.0),
        ('ANSWER: **(b)** and **(d)**', 0.0),
        ('ANSWER: **(b)**, **(d)**', 0.0),
        ('ANSWER: (b) & (d)', 0.0),
        ('ANSWER: b, a valid option', 0.0),
        ('ANSWER: a dog', 0.0),
        ('ANSWER: bad', 0.0),
        ('ANSWER: (bad)', 0.0),
    ],
)
def test_general_mcq_single_choice_english_template_controls(completion: str, expected_score: float) -> None:
    from evalscope.utils.multi_choices import MultipleChoiceTemplate

    assert (
        _score_general_mcq(
            completion,
            'B',
            multiple_correct=False,
            prompt_template=MultipleChoiceTemplate.SINGLE_ANSWER,
        )
        == expected_score
    )


@pytest.mark.parametrize(
    ('completion', 'target', 'expected_score'),
    [
        # Uppercase controls
        ('答案：B，D', ['B', 'D'], 1.0),
        ('答案：B，D', ['B'], 0.0),
        # Unambiguous lowercase
        ('答案：b，d', ['B', 'D'], 1.0),
        ('答案：b、d', ['B', 'D'], 1.0),
        ('答案：b 和 d', ['B', 'D'], 1.0),
        ('答案：b，D', ['B', 'D'], 1.0),
        ('答案：（b）、（d）', ['B', 'D'], 1.0),
        ('答案：（b），D', ['B', 'D'], 1.0),
        ('答案：（b）36 千克', ['B'], 1.0),
        # Multi-label responses must not score 1.0 when only B is correct
        ('答案：b，D', ['B'], 0.0),
        ('答案：（b）、（d）', ['B'], 0.0),
        ('答案：（b），D', ['B'], 0.0),
        ('答案：**（b）**、**（d）**', ['B'], 0.0),
        ('答案：（b）或（d）', ['B'], 0.0),
        ('答案：（b）或 D', ['B'], 0.0),
    ],
)
def test_general_mcq_multi_select_lowercase_and_controls(
    completion: str, target: list[str], expected_score: float
) -> None:
    assert _score_general_mcq(completion, target, multiple_correct=True) == expected_score


@pytest.mark.parametrize(
    ('completion', 'target', 'expected_score'),
    [
        ('ANSWER: B, D', ['B', 'D'], 1.0),
        ('ANSWER: b, d', ['B', 'D'], 1.0),
        ('ANSWER: [b, d]', ['B', 'D'], 1.0),
        ('ANSWER: b and d', ['B', 'D'], 1.0),
        ('ANSWER: b, D', ['B', 'D'], 1.0),
        ('ANSWER: (b), (d)', ['B', 'D'], 1.0),
        ('ANSWER: [b] and [D]', ['B', 'D'], 1.0),
        ('ANSWER: (b) 300', ['B'], 1.0),
        ('ANSWER: b, D', ['B'], 0.0),
        ('ANSWER: (b), (d)', ['B'], 0.0),
        ('ANSWER: [b] and [D]', ['B'], 0.0),
        ('ANSWER: **(b)** and **(d)**', ['B'], 0.0),
        ('ANSWER: **(b)**, **(d)**', ['B'], 0.0),
        ('ANSWER: (b) & (d)', ['B'], 0.0),
        ('ANSWER: B, a valid option', ['B'], 1.0),
        ('ANSWER: b, a valid option', ['A', 'B'], 0.0),
        ('ANSWER: b, a valid option', ['B'], 0.0),
        ('ANSWER: bad', ['A', 'B', 'D'], 0.0),
    ],
)
def test_general_mcq_multi_select_english_template_controls(
    completion: str, target: list[str], expected_score: float
) -> None:
    from evalscope.utils.multi_choices import MultipleChoiceTemplate

    assert (
        _score_general_mcq(
            completion,
            target,
            multiple_correct=True,
            prompt_template=MultipleChoiceTemplate.MULTIPLE_ANSWER,
        )
        == expected_score
    )
