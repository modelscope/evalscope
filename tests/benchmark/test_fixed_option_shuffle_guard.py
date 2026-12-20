"""Benchmarks whose answer options are fixed in the question or image must reject choice shuffling.

Their ``sample.choices`` holds option labels (or a copy of option text that the prompt never
renders), so the loader's shuffle only remaps ``sample.target`` and scoring no longer matches
the displayed options.
"""
import pytest

from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig

FIXED_OPTION_BENCHMARKS = ['blink', 'cmmu', 'erqa', 'logic_vista', 'mm_star', 'visulogic', 'vstar_bench']


@pytest.mark.parametrize('name', FIXED_OPTION_BENCHMARKS)
def test_fixed_option_benchmarks_reject_choice_shuffling(name: str) -> None:
    config = TaskConfig(datasets=[name], dataset_args={name: {'shuffle_choices': True}}, seed=42)
    with pytest.raises(ValueError, match='shuffle_choices=False'):
        get_benchmark(name, config)


@pytest.mark.parametrize('name', FIXED_OPTION_BENCHMARKS)
@pytest.mark.parametrize('value', [0, 1, 7, 'true', None, 1.0])
def test_fixed_option_benchmarks_require_boolean_shuffle_choices(name: str, value: object) -> None:
    config = TaskConfig(datasets=[name], dataset_args={name: {'shuffle_choices': value}}, seed=42)
    with pytest.raises(ValueError, match='shuffle_choices must be a boolean'):
        get_benchmark(name, config)


@pytest.mark.parametrize('name', FIXED_OPTION_BENCHMARKS)
def test_fixed_option_benchmarks_default_to_unshuffled(name: str) -> None:
    adapter = get_benchmark(name, TaskConfig(datasets=[name]))
    assert adapter.shuffle_choices is False
