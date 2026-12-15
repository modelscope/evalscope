import pytest

from evalscope.api.dataset.loader import DictDataLoader
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageSystem, ContentAudio, ContentImage, ContentVideo
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig


@pytest.mark.parametrize('name', ['general_vmcq', 'mmmu'])
def test_integer_seed_cannot_share_the_unshuffled_cache_identity(name: str) -> None:
    config = TaskConfig(datasets=[name], dataset_args={name: {'shuffle_choices': 0}})
    with pytest.raises(ValueError, match='shuffle_choices.*boolean.*seed'):
        get_benchmark(name, config)


def test_mmmu_open_question_keeps_its_original_message() -> None:
    config = TaskConfig(datasets=['mmmu'], dataset_args={'mmmu': {'shuffle_choices': True}})
    adapter = get_benchmark('mmmu', config)
    record = {
        'id': 'example',
        'question_type': 'open',
        'question': 'What is in <image 1>?',
        'image_1': 'dog.png',
        'answer': 'dog',
        'subfield': 'Art',
        'explanation': '',
        'img_type': 'Photo',
        'topic_difficulty': 'Easy',
    }
    sample = adapter.record_to_sample(record)
    assert adapter.process_sample_messages_input(sample, 'Art') == sample.input


@pytest.mark.parametrize('name', ['general_vmcq', 'mmmu'])
@pytest.mark.parametrize('shuffle', [False, True])
def test_inline_images_move_with_their_choices(name: str, shuffle: bool) -> None:
    choices = ['<image 4>', 'blue', 'compare <image_2> and <image 4>', 'green']
    record = {
        'question': 'Compare <image 1><image 2> twice <image_2>.',
        'options': choices,
        'answer': 'A',
        'image_2': 'stem.png',
        'image_4': 'gold.png',
    }
    if name == 'mmmu':
        record.update(
            id='example', question_type='multiple-choice', options=repr(choices),
            subfield='Art', explanation='', img_type='Photo', topic_difficulty='Easy',
        )
    args = {'shuffle_choices': shuffle, 'system_prompt': 'Solve the question.'}
    adapter = get_benchmark(name, TaskConfig(datasets=[name], dataset_args={name: args}, seed=42))
    sample = DictDataLoader(
        [record], sample_fields=adapter.record_to_sample, shuffle_choices=adapter.shuffle_choices, seed=adapter.seed
    ).load()[0]
    original = sample.input[0]
    sample.input = adapter.process_sample_messages_input(sample, 'default')
    system, user = sample.input
    assert isinstance(system, ChatMessageSystem) and system.text == args['system_prompt']
    assert user.metadata is None
    assert adapter.process_sample_messages_input(sample, 'default') == sample.input
    if shuffle:
        assert sample.target != 'A'
    else:
        assert user == original
    visible = ''.join(f'[{part.image}]' if isinstance(part, ContentImage) else part.text for part in user.content)
    assert 'Compare [stem.png] twice [stem.png].' in visible
    displayed = ['[gold.png]', 'blue', 'compare [stem.png] and [gold.png]', 'green']
    for i, line in enumerate(visible.splitlines()[-4:]):
        letter = 'ABCD'[i]
        assert line == f'{letter}) {displayed[choices.index(sample.choices[i])]}'
        state = TaskState(
            model='mock', sample=sample, output=ModelOutput.from_content('mock', f'ANSWER: {letter}'), completed=True
        )
        assert adapter.calculate_metrics(state).score.main_value == float(line == f'{letter}) [gold.png]')


def test_general_vmcq_keeps_audio_and_video_options_with_playback_hints() -> None:
    args = {'shuffle_choices': True, 'prompt_template': '{question}\n{choices}'}
    adapter = get_benchmark('general_vmcq', TaskConfig(datasets=['general_vmcq'], dataset_args={'general_vmcq': args}))
    record = {
        'question': 'Which clip?',
        'options': ['<audio 1>', '<video 1>'],
        'audio_1': 'clip.wav',
        'video_1': {'url': 'clip.mp4', 'start': 1, 'end': 3, 'fps': 2},
        'answer': 'A',
    }
    sample = DictDataLoader([record], sample_fields=adapter.record_to_sample, shuffle_choices=True, seed=42).load()[0]
    user = adapter.process_sample_messages_input(sample, 'default')[-1]
    first, video, second, audio = user.content
    assert sample.target == 'B'
    assert first.text == 'Which clip?\nA) ' and second.text == '\nB) '
    assert video == ContentVideo(video='clip.mp4', format='mp4', start=1, end=3, fps=2)
    assert audio == ContentAudio(audio='clip.wav', format='wav')
