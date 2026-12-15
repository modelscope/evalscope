import csv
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

TINY_JPEG = b64decode(
    '/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/'
    'wAALCAABAAEBAREA/8QAFAABAAAAAAAAAAAAAAAAAAAACf/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AVN//2Q=='
)

ORIGINAL_CHOICES = ['X-ray', 'Magnetic resonance imaging', 'Computed tomography', 'Ultrasound']

ROW = {
    'Figure_path': 'PMC8415802_FIG1.jpg',
    'Question': ' What is the name of the medical imaging technique used in this case? ',
    'Answer': 'Magnetic resonance imaging',
    'Choice A': ' A:X-ray ',
    'Choice B': ' B:Magnetic resonance imaging ',
    'Choice C': ' C:Computed tomography ',
    'Choice D': ' D:Ultrasound ',
    'Answer_label': 'B',
}


def _write_local_pmc_vqa(root: Path) -> Path:
    with (root / 'test_clean.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ROW))
        writer.writeheader()
        writer.writerow(ROW)
    with zipfile.ZipFile(root / 'images.zip', 'w') as archive:
        archive.writestr('images/PMC8415802_FIG1.jpg', TINY_JPEG)
    return root


@pytest.mark.parametrize(('shuffle', 'seed'), [(False, 42), (True, 42), (True, 0)])
def test_pmc_vqa_load_dataset_shuffles_and_aligns_visible_choices(
    tmp_path: Path, shuffle: bool, seed: int
) -> None:
    dataset_dir = _write_local_pmc_vqa(tmp_path)
    config = TaskConfig(
        datasets=['pmc_vqa'],
        dataset_args={'pmc_vqa': {'local_path': str(dataset_dir), 'shuffle_choices': shuffle}},
        seed=seed,
    )
    adapter = get_benchmark('pmc_vqa', config)
    sample = adapter.load_dataset()['default'][0]

    assert adapter.process_sample_messages_input(sample, 'default') == sample.input
    picture, text = sample.input[-1].content
    assert isinstance(picture, ContentImage)
    assert isinstance(text, ContentText)
    assert picture.image.startswith('data:image/jpeg;base64,')

    if shuffle:
        assert sample.choices != ORIGINAL_CHOICES
    else:
        assert sample.choices == ORIGINAL_CHOICES
        assert sample.target == 'B'

    visible = text.text.splitlines()[-4:]
    assert visible == [f'{letter}) {choice}' for letter, choice in zip('ABCD', sample.choices)]
    for line in visible:
        letter, choice = line.split(') ', 1)
        state = TaskState(
            model='mock',
            sample=sample,
            output=ModelOutput.from_content('mock', f'ANSWER: {letter}'),
            completed=True,
        )
        assert adapter.calculate_metrics(state).score.main_value == float(choice == 'Magnetic resonance imaging')


def test_pmc_vqa_process_messages_rerenders_shuffled_choices_after_loader(tmp_path: Path) -> None:
    dataset_dir = _write_local_pmc_vqa(tmp_path)
    config = TaskConfig(
        datasets=['pmc_vqa'],
        dataset_args={'pmc_vqa': {'shuffle_choices': True}},
        seed=42,
    )
    adapter = get_benchmark('pmc_vqa', config)
    with zipfile.ZipFile(dataset_dir / 'images.zip') as archive:
        adapter._image_archive = archive
        sample = DictDataLoader(
            [ROW],
            sample_fields=adapter.record_to_sample,
            shuffle_choices=adapter.shuffle_choices,
            seed=config.seed,
        ).load()[0]
    adapter._image_archive = None

    original_picture, _ = sample.input[0].content
    messages = adapter.process_sample_messages_input(sample, 'default')
    picture, text = messages[-1].content
    assert picture == original_picture
    assert sample.choices != ORIGINAL_CHOICES
    visible = text.text.splitlines()[-4:]
    assert visible == [f'{letter}) {choice}' for letter, choice in zip('ABCD', sample.choices)]


def test_pmc_vqa_shuffle_preserves_system_prompt_and_custom_template(tmp_path: Path) -> None:
    dataset_dir = _write_local_pmc_vqa(tmp_path)
    template = 'Figure question:\n{question}\nOptions ({letters}):\n{choices}\nEnd with ANSWER: [LETTER].'
    config = TaskConfig(
        datasets=['pmc_vqa'],
        dataset_args={
            'pmc_vqa': {
                'local_path': str(dataset_dir),
                'shuffle_choices': True,
                'system_prompt': 'You are a radiology assistant.',
                'prompt_template': template,
            }
        },
        seed=42,
    )
    adapter = get_benchmark('pmc_vqa', config)
    sample = adapter.load_dataset()['default'][0]

    assert sample.choices != ORIGINAL_CHOICES
    system, user = sample.input
    assert isinstance(system, ChatMessageSystem)
    assert system.text == 'You are a radiology assistant.'
    picture, text = user.content
    assert isinstance(picture, ContentImage)
    assert isinstance(text, ContentText)
    assert text.text.startswith('Figure question:\nWhat is the name of the medical imaging technique used in this case?')
    assert f'{sample.target}) Magnetic resonance imaging' in text.text
    assert adapter.benchmark_meta.evaluation_version == 'v1.1'
