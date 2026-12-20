import base64
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageSystem, ContentImage, ContentText
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.utils.multi_choices import MultipleChoiceTemplate, prompt

# Fixed PNG bytes keep the content-derived shuffle seed reproducible.
TINY_PNG_B64 = base64.b64encode(
    base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEklEQVR4nGP8z4AdMOEQH6QSAM1BAQ/oQeJvAAAAAElFTkSuQmCC')
).decode('ascii')

QUESTION = 'Which color is shown?'
ORIGINAL_CHOICES = ['red', 'blue', 'green', 'yellow']
RECORD = {
    'question_id': 'fixture_0',
    'question': QUESTION,
    'answer_options': ORIGINAL_CHOICES,
    'answer': 0,
    'relation': 'close',
    'data_source': 'mp3d',
    'image': TINY_PNG_B64,
}


def _write_local_emb_spatial_bench(root: Path) -> Path:
    (root / 'embspatial_bench.json').write_text(json.dumps([RECORD]), encoding='utf-8')
    return root


def _load_sample(tmp_path: Path, seed: int, **dataset_args: Any) -> Tuple[Any, Any]:
    dataset_dir = _write_local_emb_spatial_bench(tmp_path)
    config = TaskConfig(
        datasets=['emb_spatial_bench'],
        dataset_args={'emb_spatial_bench': {'local_path': str(dataset_dir), **dataset_args}},
        seed=seed,
    )
    adapter = get_benchmark('emb_spatial_bench', config)
    return adapter, adapter.load_dataset()['close'][0]


@pytest.mark.parametrize(('shuffle', 'seed'), [(False, 7), (True, 7), (True, 0)])
def test_emb_spatial_bench_shuffles_and_aligns_visible_choices(tmp_path: Path, shuffle: bool, seed: int) -> None:
    adapter, sample = _load_sample(tmp_path, seed=seed, shuffle_choices=shuffle)

    assert adapter.process_sample_messages_input(sample, 'close') == sample.input
    picture, text = sample.input[-1].content
    assert isinstance(picture, ContentImage)
    assert isinstance(text, ContentText)
    assert picture.image == f'data:image/jpeg;base64,{TINY_PNG_B64}'

    if shuffle:
        assert sample.choices != ORIGINAL_CHOICES
        assert sample.target == chr(65 + sample.choices.index('red'))
        assert sample.target != 'A'
    else:
        assert sample.choices == ORIGINAL_CHOICES
        assert sample.target == 'A'
        assert text.text == prompt(
            question=QUESTION, choices=ORIGINAL_CHOICES, template=MultipleChoiceTemplate.SINGLE_ANSWER_COT
        )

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
        assert adapter.calculate_metrics(state).score.main_value == float(choice == 'red')


def test_emb_spatial_bench_shuffle_preserves_system_prompt_and_custom_template(tmp_path: Path) -> None:
    template = 'Question:\n{question}\nOptions ({letters}):\n{choices}\nEnd with ANSWER: [LETTER].'
    adapter, sample = _load_sample(
        tmp_path,
        seed=7,
        shuffle_choices=True,
        system_prompt='You are a spatial reasoning assistant.',
        prompt_template=template,
    )

    assert sample.choices != ORIGINAL_CHOICES
    system, user = sample.input
    assert isinstance(system, ChatMessageSystem)
    assert system.text == 'You are a spatial reasoning assistant.'
    picture, text = user.content
    assert isinstance(picture, ContentImage)
    assert isinstance(text, ContentText)
    assert text.text.startswith(f'Question:\n{QUESTION}\nOptions (A,B,C,D):')
    assert f'{sample.target}) red' in text.text
    assert adapter.benchmark_meta.evaluation_version == 'v1.1'
