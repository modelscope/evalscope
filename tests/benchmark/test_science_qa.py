# Copyright (c) Alibaba, Inc. and its affiliates.
"""ScienceQA must show the record's context (`hint`) to the model, as the official prompt does."""
from pathlib import Path
from typing import Any

import pytest
from datasets import Dataset as HFDataset

from evalscope.api.dataset import DatasetHub
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig


def _adapter():
    return get_benchmark('science_qa', TaskConfig(datasets=['science_qa']))


def _record(hint: str) -> dict:
    return {
        'question': 'Which text structure does the text use?',
        'hint': hint,
        'choices': ['problem-solution', 'cause-effect'],
        'answer': 1,
        'image': None,
    }


def _text(sample) -> str:
    return sample.input[0].content[0].text


@pytest.mark.parametrize(
    ('hub', 'overrides', 'expected_id', 'expected_files'),
    [
        ('modelscope', {}, 'evalscope/ScienceQA', {'test': 'data/test-*.parquet'}),
        ('modelscope', {'eval_split': 'validation'}, 'evalscope/ScienceQA', {'validation': 'data/validation-*.parquet'}),
        ('modelscope', {'dataset_id': 'custom/science'}, 'custom/science', None),
        ('huggingface', {}, 'derek-thomas/ScienceQA', None),
    ],
)
def test_scienceqa_split_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hub: str,
    overrides: dict[str, str],
    expected_id: str,
    expected_files: dict[str, str] | None,
) -> None:
    def load(source: DatasetHub, split: str, **kwargs: Any) -> HFDataset:
        assert source.data_id_or_path == expected_id
        assert split == overrides.get('eval_split', 'test')
        assert kwargs.get('data_files') == expected_files
        return HFDataset.from_list([_record('Read the passage.')])

    monkeypatch.setattr(DatasetHub, 'load', load)
    config = TaskConfig(
        datasets=['science_qa'], dataset_hub=hub, dataset_args={'science_qa': overrides}, dataset_dir=str(tmp_path)
    )
    dataset = get_benchmark('science_qa', config).load_dataset()
    assert dataset['default'][0].target == 'B'


def test_context_is_included_before_the_question() -> None:
    text = _text(_adapter().record_to_sample(_record('Read the text.\nWatching TV results in too much sitting.')))
    assert 'Context: Read the text.\nWatching TV results in too much sitting.\nWhich text structure' in text


def test_empty_context_is_omitted() -> None:
    text = _text(_adapter().record_to_sample(_record('')))
    assert 'Context' not in text
    assert '\n\nWhich text structure does the text use?\n\n' in text


def test_evaluation_version_bumped_for_prompt_change() -> None:
    assert _adapter()._benchmark_meta.evaluation_version == 'v1.2'
