import json
from pathlib import Path

import pytest

from evalscope.api.benchmark import DataAdapter
from evalscope.api.dataset.loader import DictDataLoader
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageSystem, ContentImage
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.models.mockllm import MockLLM
from evalscope.run import run_task


def _adapter(mode: str, shuffle: object, seed: int = 42) -> DataAdapter:
    config = TaskConfig(
        datasets=['mmmu_pro'],
        seed=seed,
        dataset_args={
            'mmmu_pro': {
                'shuffle_choices': shuffle,
                'system_prompt': 'Solve the question.',
                'extra_params': {'dataset_format': mode},
            }
        },
    )
    return get_benchmark('mmmu_pro', config)


@pytest.mark.parametrize('count', [4, 10])
@pytest.mark.parametrize(
    ('shuffle', 'seed'), [(False, 42), (True, 42), (True, 0)], ids=['default', 'task-seed', 'task-seed-zero']
)
def test_standard_choices_keep_their_text_images_and_gold_letter(count: int, shuffle: bool, seed: int) -> None:
    adapter = _adapter(f'standard ({count} options)', shuffle, seed)
    choices = ['plain', '<image 4>', 'compare <image_2> with <image 4>', 'last'] + [str(i) for i in range(4, count)]
    record = {
        'id': 'example',
        'subject': 'Art',
        'question': 'Compare <image 1><image 2> twice <image_2>.',
        'options': repr(choices),
        'answer': 'B',
        'image_2': 'stem.png',
        'image_4': 'gold.png',
    }
    loader = DictDataLoader(
        [record], sample_fields=adapter.record_to_sample, shuffle_choices=adapter.shuffle_choices, seed=adapter.seed
    )
    sample = loader.load()[0]
    repeated = loader.load()[0]
    assert (sample.choices, sample.target) == (repeated.choices, repeated.target)
    sample.input = adapter.process_sample_messages_input(sample, 'Art')
    system, user = sample.input
    assert isinstance(system, ChatMessageSystem) and system.text == 'Solve the question.'
    assert user.metadata is None
    assert adapter.process_sample_messages_input(sample, 'Art') == sample.input
    visible = ''.join(f'[{part.image}]' if isinstance(part, ContentImage) else part.text for part in user.content)
    assert 'Compare [stem.png] twice [stem.png].' in visible
    options = visible.splitlines()[-count:]
    displayed = ['plain', '[gold.png]', 'compare [stem.png] with [gold.png]', 'last', *choices[4:]]
    if shuffle:
        assert sample.choices != choices
    for i, line in enumerate(options):
        letter = chr(ord('A') + i)
        assert line == f'{letter}) {displayed[choices.index(sample.choices[i])]}'
        state = TaskState(
            model='mock', sample=sample, output=ModelOutput.from_content('mock', f'ANSWER: {letter}'), completed=True
        )
        assert adapter.calculate_metrics(state).score.main_value == float(line == f'{letter}) [gold.png]')


def test_vision_rejects_shuffling_embedded_choices() -> None:
    with pytest.raises(ValueError, match='shuffle_choices.*vision'):
        _adapter('vision', True)


@pytest.mark.parametrize('value', [0, 1, 7, 'true', None, 1.0])
def test_shuffle_choices_requires_a_boolean(value: object) -> None:
    with pytest.raises(ValueError, match='shuffle_choices.*boolean.*seed'):
        _adapter('standard (4 options)', value)


def test_integer_zero_cannot_resume_unshuffled_predictions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / 'dataset'
    source.mkdir()
    (source / 'README.md').write_text(
        '---\nconfigs:\n- config_name: standard (4 options)\n  data_files:\n  - split: test\n    path: test.jsonl\n---\n'
    )
    record = {
        'id': 'example',
        'subject': 'Art',
        'question': 'Choose red.',
        'options': "['red', 'blue', 'green', 'yellow']",
        'answer': 'A',
    }
    (source / 'test.jsonl').write_text(json.dumps(record) + '\n')
    monkeypatch.setattr(MockLLM, 'default_output', 'ANSWER: A')
    work_dir = tmp_path / 'run'
    dataset_args = {'mmmu_pro': {'local_path': str(source), 'subset_list': ['Art'], 'shuffle_choices': False}}
    config = dict(
        model='mmmu-pro-mock', eval_type='mock_llm', datasets=['mmmu_pro'], dataset_args=dataset_args,
        seed=42, no_timestamp=True, work_dir=str(work_dir),
    )
    report = run_task(TaskConfig(**config))['mmmu_pro']
    assert (report.score, report.num) == (1.0, 1)
    predictions = list((work_dir / 'predictions').rglob('*.jsonl'))
    assert len(predictions) == 1
    protected = [work_dir / 'configs' / 'task_config.yaml', *predictions, *(work_dir / 'reviews').rglob('*.jsonl')]
    before = {path: path.read_bytes() for path in protected}

    dataset_args['mmmu_pro']['shuffle_choices'] = 0
    with pytest.raises(ValueError, match='shuffle_choices.*boolean.*seed'):
        run_task(TaskConfig(**config, use_cache=str(work_dir)))
    assert {path: path.read_bytes() for path in protected} == before


def test_vision_scores_the_letter_printed_in_the_image() -> None:
    adapter = _adapter('vision', False)
    record = {'id': 'example', 'subject': 'Art', 'options': "['one', 'two']", 'answer': 'B', 'image': 'question.png'}
    sample = adapter.record_to_sample(record)
    sample.input = adapter.process_sample_messages_input(sample, 'Art')
    text, picture = sample.input[-1].content
    assert 'one of A,B' in text.text and picture.image == 'question.png'
    for letter, score in [('A', 0.0), ('B', 1.0)]:
        state = TaskState(
            model='mock', sample=sample, output=ModelOutput.from_content('mock', f'ANSWER: {letter}'), completed=True
        )
        assert adapter.calculate_metrics(state).score.main_value == score
