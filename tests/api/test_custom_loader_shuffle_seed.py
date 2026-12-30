"""Benchmarks with a custom `load()` must shuffle with the run seed, not with the global random state."""

import json
import random
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from evalscope.api.dataset import Sample
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig

COUNT = 20


@pytest.fixture(autouse=True)
def preserve_random_state() -> Iterator[None]:
    state = random.getstate()
    try:
        yield
    finally:
        random.setstate(state)


def _module(monkeypatch: pytest.MonkeyPatch, name: str, **attributes: Any) -> None:
    module = ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)


def _cc_ocr_v2(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    monkeypatch.setattr('evalscope.benchmarks.cc_ocr_v2.cc_ocr_v2_adapter.check_import', lambda *a, **k: True)
    for folder, suffix in (('question', 'txt'), ('answer', 'txt'), ('images', 'jpg')):
        directory = tmp_path / 'qa' / 'dashboards_fact_qa' / folder / 'scenario'
        directory.mkdir(parents=True)
        for index in range(COUNT):
            (directory / f'{index:02d}.{suffix}').write_text(str(index), encoding='utf-8')
    return {'dataset_id': str(tmp_path), 'subset_list': ['dashboards_fact_qa']}


def _needle_haystack(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    adapter = 'evalscope.benchmarks.needle_haystack.needle_haystack_adapter'
    monkeypatch.setattr(f'{adapter}.check_import', lambda *a, **k: True)
    tokenizer = SimpleNamespace(
        encode=lambda text, **kwargs: [ord(char) for char in text],
        decode=lambda tokens: ''.join(map(chr, tokens)),
    )
    monkeypatch.setattr(
        f'{adapter}.NeedleHaystackAdapter._init_tokenizer', lambda self: setattr(self, 'tokenizer', tokenizer)
    )
    (tmp_path / 'PaulGraham_Essays.txt').write_text('A sentence. ' * 200, encoding='utf-8')
    params = {
        'context_lengths_min': 500,
        'context_lengths_max': 1000,
        'context_lengths_num_intervals': 2,
        'document_depth_percent_intervals': COUNT // 2,
    }
    return {'dataset_id': str(tmp_path), 'subset_list': ['english'], 'extra_params': params}


def _claw_eval(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    adapter = 'evalscope.benchmarks.claw_eval.claw_eval_adapter'
    monkeypatch.setattr(f'{adapter}.check_import', lambda *a, **k: True)
    records = [{'task_id': f'task-{index}', 'split': 'general'} for index in range(COUNT)]
    monkeypatch.setattr(f'{adapter}.load_task_manifest', lambda **kwargs: records)
    return {'subset_list': ['general']}


def _terminal_bench_v2(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    adapter = 'evalscope.benchmarks.terminal_bench.terminal_bench_adapter'
    monkeypatch.setattr(f'{adapter}.check_import', lambda *a, **k: True)
    monkeypatch.setattr(f'{adapter}.version', lambda package: '0.28.0')
    monkeypatch.setattr(f'{adapter}._validate_environment_requirements', lambda environment: None)

    class DatasetConfig:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def get_task_configs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(model_dump=lambda index=index, **kwargs: {'task': index}) for index in range(COUNT)]

    _module(monkeypatch, 'harbor.models.job.config', DatasetConfig=DatasetConfig)
    return {}


def _tau_bench(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    monkeypatch.setattr('evalscope.benchmarks.tau_bench.tau_bench.tau_bench_adapter.check_import', lambda *a, **k: True)
    _module(
        monkeypatch,
        'evalscope.benchmarks.tau_bench.tau_bench.generation',
        create_env=lambda name, split: SimpleNamespace(tasks=range(COUNT)),
    )
    return {'subset_list': ['airline']}


def _tau2(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: int) -> dict[str, Any]:
    adapter = f'evalscope.benchmarks.tau_bench.tau{version}_bench.tau{version}_bench_adapter'
    monkeypatch.setattr(f'{adapter}.check_import', lambda *a, **k: True)
    monkeypatch.setenv('TAU2_DATA_DIR', str(tmp_path))
    tasks = [
        SimpleNamespace(
            model_dump=lambda index=index, **kwargs: {
                'id': str(index),
                'description': {'purpose': f'purpose-{index}'},
                'user_scenario': {'instructions': {'domain': 'airline', 'reason_for_call': f'reason-{index}'}},
            }
        )
        for index in range(COUNT)
    ]
    registry = SimpleNamespace(get_tasks_loader=lambda domain: lambda: tasks)
    _module(monkeypatch, 'tau2')
    _module(monkeypatch, 'tau2.registry', registry=registry)
    return {'dataset_id': str(tmp_path), 'subset_list': ['airline']}


def _tau2_bench(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    return _tau2(monkeypatch, tmp_path, 2)


def _tau3_bench(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    return _tau2(monkeypatch, tmp_path, 3)


CASES = [
    pytest.param('cc_ocr_v2', _cc_ocr_v2, id='cc_ocr_v2'),
    pytest.param('needle_haystack', _needle_haystack, id='needle_haystack'),
    pytest.param('claw_eval', _claw_eval, id='claw_eval'),
    pytest.param('terminal_bench_v2', _terminal_bench_v2, id='harbor'),
    pytest.param('tau_bench', _tau_bench, id='tau_bench'),
    pytest.param('tau2_bench', _tau2_bench, id='tau2_bench'),
    pytest.param('tau3_bench', _tau3_bench, id='tau3_bench'),
]


def _describe(sample: Sample) -> str:
    return json.dumps([str(sample.target), sample.metadata], sort_keys=True, default=str)


def _load(name: str, dataset_args: dict[str, Any], *, seed: int | None, shuffle: bool, global_seed: int) -> list[str]:
    config = TaskConfig(
        model='mock', eval_type='mock_llm', datasets=[name], seed=seed, dataset_args={name: {**dataset_args, 'shuffle': shuffle}}
    )
    adapter = get_benchmark(name, config)
    random.seed(global_seed)
    datasets, _ = adapter.load()
    return [_describe(sample) for dataset in datasets.values() for sample in dataset]


@pytest.mark.parametrize(('name', 'prepare'), CASES)
def test_custom_loader_shuffles_with_the_run_seed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str, prepare: Any
) -> None:
    dataset_args = prepare(monkeypatch, tmp_path)
    ordered = _load(name, dataset_args, seed=42, shuffle=False, global_seed=1)
    assert len(set(ordered)) == COUNT
    expected = list(ordered)
    random.Random(42).shuffle(expected)

    first = _load(name, dataset_args, seed=42, shuffle=True, global_seed=1)
    second = _load(name, dataset_args, seed=42, shuffle=True, global_seed=2)

    # Cached predictions are matched to samples by position, so the order must not depend on earlier random calls.
    assert first == second == expected


@pytest.mark.parametrize(('name', 'prepare'), CASES)
def test_custom_loader_without_a_seed_keeps_the_global_random_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str, prepare: Any
) -> None:
    dataset_args = prepare(monkeypatch, tmp_path)
    expected = _load(name, dataset_args, seed=None, shuffle=False, global_seed=1)
    random.Random(7).shuffle(expected)

    assert _load(name, dataset_args, seed=None, shuffle=True, global_seed=7) == expected
