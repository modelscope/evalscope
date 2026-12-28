from base64 import b64decode

import pytest

from evalscope.api.dataset.loader import DictDataLoader
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ContentImage, ContentText
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig


@pytest.mark.parametrize(
    ('name', 'seed'),
    [
        ('science_qa', 7),
        ('a_okvqa', 7),
        ('ai2d', 0),
        ('seed_bench_2_plus', 0),
        ('math_vista', 0),
        ('math_vision', 0),
        ('micro_vqa', 7),
        ('cc_bench', 7),
        ('mm_bench', 7),
    ],
)
@pytest.mark.parametrize('shuffle', [False, True])
def test_visible_choice_matches_scored_label(name: str, seed: int, shuffle: bool) -> None:
    choices = ['red', 'blue', 'green', 'yellow']
    # Fixed PNG bytes keep the content-derived shuffle seed reproducible.
    image = b64decode(
        'iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEklEQVR4nGP8z4AdMOEQH6QSAM1BAQ/oQeJvAAAAAElFTkSuQmCC'
    )
    record = {
        'question': 'Which color is shown?',
        'hint': 'Look at the square.',
        'choices': choices,
        'options': choices,
        'image': {'bytes': image},
        'images_list': [{'bytes': image}],
        'answer': 0,
        'correct_choice_idx': 0,
        'correct_index': 0,
        **{letter: choice for letter, choice in zip('ABCD', choices)},
    }
    if name == 'seed_bench_2_plus':
        record.update({f'choice_{letter}': choice for letter, choice in zip('ABCD', choices)})
        record.update(dict.fromkeys(
            ('data_id', 'question_id', 'question_image_subtype', 'data_source', 'data_type', 'level', 'subpart', 'version'),
            'fixture',
        ))
        record.update(answer='A', question_image_type='chart')
    elif name in ('cc_bench', 'mm_bench'):
        record['answer'] = 'A'
    elif name == 'math_vista':
        record.update(
            decoded_image=record['image'], answer='red', question_type='multi_choice', answer_type='text', metadata={}
        )
    elif name == 'math_vision':
        record.update(
            decoded_image=record['image'], answer='A', image='square.png', id='1', level=1, subject='geometry', solution=''
        )

    config = TaskConfig(datasets=[name], dataset_args={name: {'shuffle_choices': shuffle}}, seed=seed)
    if shuffle and name in ('cc_bench', 'mm_bench'):
        with pytest.raises(ValueError, match='CircularEval.*shuffle_choices=True'):
            get_benchmark(name, config)
        return
    adapter = get_benchmark(name, config)
    sample = DictDataLoader(
        [record], sample_fields=adapter.record_to_sample, shuffle_choices=adapter.shuffle_choices, seed=config.seed
    ).load()[0]
    if name in ('math_vista', 'math_vision') and not shuffle:
        assert 'question' not in sample.metadata
    original_text, original_image = sample.input[0].content
    sample.input = adapter.process_sample_messages_input(sample, sample.subset_key or 'default')
    text, picture = sample.input[-1].content
    assert isinstance(text, ContentText)
    assert isinstance(picture, ContentImage) and picture == original_image
    assert 'Which color is shown?' in text.text
    if name == 'science_qa':
        assert 'Context: Look at the square.' in text.text
    if name == 'mm_bench':
        assert 'Hint: Look at the square.\nQuestion: Which color is shown?' in text.text
    if shuffle:
        assert sample.target != 'A'
    else:
        assert text == original_text
    visible = text.text.splitlines()[-len(choices):]
    assert visible == [f'{letter}) {choice}' for letter, choice in zip('ABCD', sample.choices)]
    for line in visible:
        letter, choice = line.split(') ', 1)
        state = TaskState(
            model='mock', sample=sample, output=ModelOutput.from_content('mock', f'ANSWER: {letter}'), completed=True
        )
        assert adapter.calculate_metrics(state).score.main_value == float(choice == 'red')


@pytest.mark.parametrize('name', ['math_vista', 'math_vision', 'micro_vqa', 'cc_bench', 'mm_bench'])
@pytest.mark.parametrize('value', [0, 1, 7, 'true', None, 1.0])
def test_choice_shuffle_rejects_non_boolean_switches(name: str, value: object) -> None:
    # The loader treats 0 and 1 as seeds, but the cache identity treats them as False and True.
    config = TaskConfig(datasets=[name], dataset_args={name: {'shuffle_choices': value}}, seed=42)
    with pytest.raises(ValueError, match='shuffle_choices.*boolean.*seed'):
        get_benchmark(name, config)


@pytest.mark.parametrize('name', ['math_vista', 'math_vision'])
def test_shuffle_preserves_free_form_math_prompt(name: str) -> None:
    config = TaskConfig(datasets=[name], dataset_args={name: {'shuffle_choices': True}})
    adapter = get_benchmark(name, config)
    record = {'question': 'How many sides does a square have?', 'decoded_image': None, 'answer': '4'}
    if name == 'math_vista':
        record.update(question_type='free_form', answer_type='integer', precision=None, metadata={})
    else:
        record.update(options=[], id='1', image='square.png', level=1, subject='geometry', solution='')
    sample = adapter.record_to_sample(record)
    assert adapter.process_sample_messages_input(sample, sample.subset_key or 'default') == sample.input


@pytest.mark.parametrize(
    ('name', 'shuffle'), [('micro_vqa', False), ('micro_vqa', True), ('cc_bench', False), ('mm_bench', False)]
)
def test_choice_benchmarks_accept_supported_shuffle_switches(name: str, shuffle: bool) -> None:
    config = TaskConfig(datasets=[name], dataset_args={name: {'shuffle_choices': shuffle}}, seed=42)
    assert get_benchmark(name, config).shuffle_choices is shuffle
