from base64 import b64decode
from io import BytesIO

import pytest
from PIL import Image

from evalscope.api.dataset.loader import DictDataLoader
from evalscope.api.evaluator import TaskState
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.models.utils.openai import openai_chat_messages


@pytest.mark.parametrize('shuffle', [False, True])
@pytest.mark.parametrize(('use_image', 'use_audio', 'custom_prompt'), [
    (True, True, False), (True, False, False), (False, True, False), (False, False, False), (False, False, True),
])
def test_displayed_choices_and_media_reach_the_model(
    shuffle: bool, use_image: bool, use_audio: bool, custom_prompt: bool,
) -> None:
    image_buffer = BytesIO()
    Image.new('RGB', (1, 1), 'red').save(image_buffer, format='PNG')
    image = image_buffer.getvalue()
    audio = (bytes.fromhex('ff e3 18 c4') + bytes(68)) * 3  # Three silent MP3 frames.
    record = {
        'index': 0, 'task type': 'reasoning', 'audio type': 'music',
        'question': 'Which instrument is playing?', 'options': ['drum', 'flute', 'piano', 'bell'], 'answer': 'piano',
        'image': {'bytes': image}, 'audio': {'bytes': audio},
        'image content': 'A stage.', 'audio content': 'A melody.',
    }
    args = {'shuffle_choices': shuffle, 'extra_params': {'use_image': use_image, 'use_audio': use_audio}}
    if custom_prompt:
        args['prompt_template'] = 'Listen and choose: {question}\n{choices}'
    config = TaskConfig(datasets=['omni_bench'], dataset_args={'omni_bench': args}, seed=42)
    adapter = get_benchmark('omni_bench', config)
    sample = DictDataLoader(
        [record], sample_fields=adapter.record_to_sample, shuffle_choices=adapter.shuffle_choices, seed=config.seed,
    ).load()[0]
    original_prompt = sample.input[0].content[0].text
    sample.input = adapter.process_sample_messages_input(sample, 'default')
    text_part, image_part, audio_part = openai_chat_messages(sample.input)[-1]['content']

    text = text_part['text']
    assert record['question'] in text
    if custom_prompt:
        assert text.startswith('Listen and choose: ')
    if shuffle:
        assert sample.choices != record['options']
    else:
        assert text == original_prompt
    visible = text.splitlines()[-4:]
    assert visible == [f'{letter}) {choice}' for letter, choice in zip('ABCD', sample.choices)]
    for line in visible:
        letter, choice = line.split(') ', 1)
        state = TaskState(
            model='mock', sample=sample, output=ModelOutput.from_content('mock', f'ANSWER: {letter}'), completed=True,
        )
        assert adapter.calculate_metrics(state).score.main_value == float(choice == record['answer'])

    if use_image:
        assert image_part['type'] == 'image_url'
        assert b64decode(image_part['image_url']['url'].split(',', 1)[1], validate=True) == image
    else:
        assert image_part == {'type': 'text', 'text': '[Image Alternative Text]: A stage.'}
    if use_audio:
        assert audio_part['type'] == 'input_audio' and audio_part['input_audio']['format'] == 'mp3'
        assert b64decode(audio_part['input_audio']['data'], validate=True) == audio
    else:
        assert audio_part == {'type': 'text', 'text': '[Audio Alternative Text]: A melody.'}
