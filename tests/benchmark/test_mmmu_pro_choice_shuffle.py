import pytest

from evalscope.api.benchmark import DataAdapter
from evalscope.api.dataset.loader import DictDataLoader
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageSystem, ContentImage
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig


def _adapter(mode: str, shuffle: bool | int) -> DataAdapter:
    config = TaskConfig(
        datasets=['mmmu_pro'],
        seed=42,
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
@pytest.mark.parametrize('shuffle', [False, True, 0], ids=['default', 'task-seed', 'seed-zero'])
def test_standard_choices_keep_their_text_images_and_gold_letter(count: int, shuffle: bool | int) -> None:
    adapter = _adapter(f'standard ({count} options)', shuffle)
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
    sample = DictDataLoader(
        [record], sample_fields=adapter.record_to_sample, shuffle_choices=adapter.shuffle_choices, seed=42
    ).load()[0]
    sample.input = adapter.process_sample_messages_input(sample, 'Art')
    system, user = sample.input
    assert isinstance(system, ChatMessageSystem) and system.text == 'Solve the question.'
    assert user.metadata is None
    assert adapter.process_sample_messages_input(sample, 'Art') == sample.input
    visible = ''.join(f'[{part.image}]' if isinstance(part, ContentImage) else part.text for part in user.content)
    assert 'Compare [stem.png] twice [stem.png].' in visible
    options = visible.splitlines()[-count:]
    displayed = ['plain', '[gold.png]', 'compare [stem.png] with [gold.png]', 'last', *choices[4:]]
    if shuffle is not False:
        assert sample.choices != choices
    for i, line in enumerate(options):
        letter = chr(ord('A') + i)
        assert line == f'{letter}) {displayed[choices.index(sample.choices[i])]}'
        state = TaskState(
            model='mock', sample=sample, output=ModelOutput.from_content('mock', f'ANSWER: {letter}'), completed=True
        )
        assert adapter.calculate_metrics(state).score.main_value == float(line == f'{letter}) [gold.png]')


@pytest.mark.parametrize('shuffle', [True, 0, 7], ids=['task-seed', 'seed-zero', 'explicit-seed'])
def test_vision_rejects_shuffling_embedded_choices(shuffle: bool | int) -> None:
    with pytest.raises(ValueError, match='shuffle_choices.*vision'):
        _adapter('vision', shuffle)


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
