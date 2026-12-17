"""Test how general_mcq loads option columns and values."""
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


@pytest.mark.parametrize('answer', ['D', ['A', 'B']], ids=['missing-answer', 'missing-distractor'])
def test_jsonl_rejects_gaps_in_option_columns(tmp_path: Path, answer: str | list[str]) -> None:
    row = {'id': 'gap-1', 'question': 'Pick', 'A': 'red', 'B': 'blue', 'D': 'green', 'answer': answer}
    (tmp_path / 'quiz_val.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
    adapter = _adapter(
        local_path=str(tmp_path),
        subset_list=['quiz'],
        extra_params={'multiple_correct': isinstance(answer, list)},
    )

    with pytest.raises(ValueError, match=r'missing option C before D .*id=gap-1'):
        adapter.load_dataset()


@pytest.mark.parametrize('answer', ['C', ['A', 'C']], ids=['single', 'multiple'])
def test_answer_must_refer_to_an_existing_option(answer: str | list[str]) -> None:
    adapter = _adapter(extra_params={'multiple_correct': isinstance(answer, list)})
    row = {'id': 'bad-target', 'question': 'Pick', 'A': 'x', 'B': 'y', 'answer': answer}

    with pytest.raises(ValueError, match=r'C.*id=bad-target'):
        adapter.record_to_sample(row)


@pytest.mark.parametrize('options', [{}, {'A': 'x'}])
def test_at_least_two_options_are_required(options: dict[str, str]) -> None:
    with pytest.raises(ValueError, match=r'at least two options.*id=too-few'):
        _adapter().record_to_sample({'id': 'too-few', 'question': 'Pick', **options, 'answer': 'A'})


def test_multiple_choice_requires_a_nonempty_answer() -> None:
    adapter = _adapter(extra_params={'multiple_correct': True})
    with pytest.raises(ValueError, match=r'answer.*id=empty'):
        adapter.record_to_sample({'id': 'empty', 'question': 'Pick', 'A': 'x', 'B': 'y', 'answer': []})


@pytest.mark.parametrize('answer', ['b', ['A', 'B']], ids=['single', 'multiple'])
def test_two_options_accept_valid_answers(answer: str | list[str]) -> None:
    adapter = _adapter(extra_params={'multiple_correct': isinstance(answer, list)})
    sample = adapter.record_to_sample({'question': 'Pick', 'A': 'x', 'B': 'y', 'answer': answer})
    assert sample.target == answer


@pytest.mark.parametrize('answer', [' B ', [' B ']], ids=['single', 'multiple'])
def test_padded_answers_follow_shuffled_choices(tmp_path: Path, answer: str | list[str]) -> None:
    row = {'id': 'padded', 'question': 'Which is two?', 'A': 'one', 'B': 'two', 'answer': answer}
    (tmp_path / 'quiz_val.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
    multiple = isinstance(answer, list)
    adapter = _adapter(
        local_path=str(tmp_path),
        subset_list=['quiz'],
        shuffle_choices=True,
        extra_params={'multiple_correct': multiple},
    )

    sample = adapter.load_dataset()['quiz'][0]
    expected = 'AB'[sample.choices.index('two')]
    assert sample.target == ([expected] if multiple else expected)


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
