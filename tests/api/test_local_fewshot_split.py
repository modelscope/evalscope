"""Few-shot examples of a local dataset must not come from the evaluation file."""
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig


def _rows(prefix: str, count: int) -> List[Dict[str, Any]]:
    return [{
        'question': f'{prefix}{i}?',
        'A': 'x',
        'B': 'y',
        'C': 'z',
        'D': 'w',
        'answer': 'ABCD'[i % 4],
    } for i in range(count)]


def _write(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


def _adapter(local_path: Path, few_shot_num: int):
    return get_benchmark(
        'general_mcq',
        TaskConfig(
            model='mock',
            datasets=['general_mcq'],
            dataset_args={
                'general_mcq': {
                    'local_path': str(local_path),
                    'subset_list': ['mydata'],
                    'few_shot_num': few_shot_num
                }
            },
        ),
    )


@pytest.mark.parametrize('single_file', [False, True])
def test_fewshot_examples_are_not_taken_from_the_evaluation_file(tmp_path: Path, single_file: bool) -> None:
    # Without a separate dev file the eval questions were shown as demonstrations, answers included.
    _write(tmp_path / 'mydata.jsonl', _rows('Q', 4))
    local_path = tmp_path / 'mydata.jsonl' if single_file else tmp_path

    with pytest.raises(FileNotFoundError, match='split="dev"'):
        _adapter(local_path, few_shot_num=2).load_dataset()


@pytest.mark.parametrize('single_file', [False, True])
def test_split_less_file_still_loads_without_few_shot(tmp_path: Path, single_file: bool) -> None:
    _write(tmp_path / 'mydata.jsonl', _rows('Q', 4))
    local_path = tmp_path / 'mydata.jsonl' if single_file else tmp_path

    dataset = _adapter(local_path, few_shot_num=0).load_dataset()

    assert len(dataset['mydata']) == 4


def test_fewshot_examples_come_from_the_dev_file_next_to_a_split_less_eval_file(tmp_path: Path) -> None:
    _write(tmp_path / 'mydata.jsonl', _rows('Q', 4))
    _write(tmp_path / 'mydata_dev.jsonl', _rows('Demo', 2))
    adapter = _adapter(tmp_path, few_shot_num=2)

    dataset = adapter.load_dataset()

    assert [sample.input for sample in adapter.fewshot_dataset['mydata']] == ['Demo0?', 'Demo1?']
    prompt = dataset['mydata'][0].input[-1].text
    assert prompt.count('Q0?') == 1
    assert 'Demo0?' in prompt
