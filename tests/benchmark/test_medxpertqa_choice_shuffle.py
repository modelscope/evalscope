import zipfile
from base64 import b64decode
from pathlib import Path

import pytest

from evalscope.api.dataset.loader import DictDataLoader
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageSystem, ContentImage, ContentText
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig

PNG_A = b64decode(
    'iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEklEQVR4nGP8z4AdMOEQH6QSAM1BAQ/oQeJvAAAAAElFTkSuQmCC'
)
PNG_B = b64decode(
    'iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEklEQVR4nGP4z8DAwMDAwMDAAAA3AwH/m4u47gAAAABJRU5ErkJggg=='
)


def _text_record() -> dict:
    options = {chr(ord('A') + i): f'Option text {i}' for i in range(10)}
    return {
        'id': 'Text-0',
        'question': 'Which finding is most specific?\nAnswer Choices: (A) Option text 0 ...',
        'options': options,
        'label': 'A',
        'medical_task': 'Diagnosis',
        'body_system': 'Cardiovascular',
        'question_type': 'Reasoning',
    }


def _mm_record() -> dict:
    options = {chr(ord('A') + i): f'Imaging finding {i}' for i in range(5)}
    return {
        'id': 'MM-0',
        'question': 'What is shown on the scans?\nAnswer Choices: (A) Imaging finding 0 ...',
        'options': options,
        'label': 'A',
        'images': ['scan-a.png', 'scan-b.png'],
        'medical_task': 'Diagnosis',
        'body_system': 'Skeletal',
        'question_type': 'Reasoning',
    }


def _write_archive(path: Path) -> Path:
    archive_path = path / 'images.zip'
    with zipfile.ZipFile(archive_path, 'w') as zf:
        zf.writestr('images/scan-a.png', PNG_A)
        zf.writestr('images/scan-b.png', PNG_B)
    return archive_path


@pytest.mark.parametrize('subset', ['Text', 'MM'])
@pytest.mark.parametrize(('shuffle', 'seed'), [(False, 42), (True, 42), (True, 0)])
def test_medxpertqa_visible_choices_match_scored_label(
    tmp_path: Path, subset: str, shuffle: bool, seed: int
) -> None:
    record = _text_record() if subset == 'Text' else _mm_record()
    gold_text = record['options'][record['label']]
    config = TaskConfig(
        datasets=['medxpertqa'],
        dataset_args={'medxpertqa': {'subset_list': [subset], 'shuffle_choices': shuffle}},
        seed=seed,
    )
    adapter = get_benchmark('medxpertqa', config)

    if subset == 'MM':
        archive_path = _write_archive(tmp_path)
        with zipfile.ZipFile(archive_path) as archive:
            adapter._image_archive = archive
            try:
                sample = DictDataLoader(
                    [record],
                    sample_fields=adapter.record_to_sample,
                    shuffle_choices=adapter.shuffle_choices,
                    seed=config.seed,
                ).load()[0]
            finally:
                adapter._image_archive = None
    else:
        sample = DictDataLoader(
            [record],
            sample_fields=adapter.record_to_sample,
            shuffle_choices=adapter.shuffle_choices,
            seed=config.seed,
        ).load()[0]

    original_parts = list(sample.input[0].content)
    sample.input = adapter.process_sample_messages_input(sample, subset)
    assert adapter.process_sample_messages_input(sample, subset) == sample.input

    system, user = sample.input
    assert isinstance(system, ChatMessageSystem)
    assert system.text == 'You are a helpful medical assistant.'
    assert isinstance(user.content[0], ContentText)
    assert user.content[1:] == original_parts[1:]
    if subset == 'MM':
        assert len(user.content) == 3
        assert all(isinstance(part, ContentImage) for part in user.content[1:])
    else:
        assert len(user.content) == 1

    if not shuffle:
        assert user.content[0] == original_parts[0]
        assert sample.target == 'A'
    else:
        assert sample.choices != [record['options'][k] for k in sorted(record['options'])]

    n_choices = len(record['options'])
    letters = [chr(ord('A') + i) for i in range(n_choices)]
    visible = user.content[0].text.splitlines()[-n_choices:]
    assert visible == [f'{letter}) {choice}' for letter, choice in zip(letters, sample.choices)]
    for line in visible:
        letter, choice = line.split(') ', 1)
        state = TaskState(
            model='mock',
            sample=sample,
            output=ModelOutput.from_content('mock', f'ANSWER: {letter}'),
            completed=True,
        )
        assert adapter.calculate_metrics(state).score.main_value == float(choice == gold_text)


def test_medxpertqa_shuffle_respects_custom_prompt_template() -> None:
    record = _text_record()
    template = 'Medical stem:\n{question}\nChoices ({letters}):\n{choices}\nReply with ANSWER: [LETTER].'
    config = TaskConfig(
        datasets=['medxpertqa'],
        dataset_args={'medxpertqa': {'subset_list': ['Text'], 'shuffle_choices': True, 'prompt_template': template}},
        seed=42,
    )
    adapter = get_benchmark('medxpertqa', config)
    sample = DictDataLoader(
        [record],
        sample_fields=adapter.record_to_sample,
        shuffle_choices=adapter.shuffle_choices,
        seed=config.seed,
    ).load()[0]
    sample.input = adapter.process_sample_messages_input(sample, 'Text')
    text = sample.input[-1].content[0].text
    assert text.startswith('Medical stem:\nWhich finding is most specific?')
    assert 'Reply with ANSWER: [LETTER].' in text
    assert f'{sample.target}) Option text 0' in text
    assert adapter.benchmark_meta.evaluation_version == 'v1.1'
