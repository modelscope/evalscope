"""Weighted and uniform collection sampling must spread the rounding remainder, not give it all to the last dataset."""

from collections import Counter
from typing import List, Optional, Type

import pytest

from evalscope.api.dataset import DatasetDict, MemoryDataset, Sample
from evalscope.collections import CollectionSchema, DatasetInfo, UniformSampler, WeightedSampler
from evalscope.collections.sampler import Sampler


def _sample_counts(
    sampler_cls: Type[Sampler],
    sizes: List[int],
    budget: int,
    monkeypatch: pytest.MonkeyPatch,
    weights: Optional[List[float]] = None,
) -> List[int]:
    sources = {
        str(i): DatasetDict({'default': MemoryDataset([Sample(input=f'{i}/{j}') for j in range(size)])})
        for i, size in enumerate(sizes)
    }
    monkeypatch.setattr(DatasetInfo, 'get_data', lambda dataset: sources[dataset.name])
    weights = weights or [1.0] * len(sizes)
    schema = CollectionSchema(
        name='index', datasets=[DatasetInfo(name=name, weight=weight) for name, weight in zip(sources, weights)]
    )

    entries = sampler_cls(schema).sample(budget)

    assert len({entry['prompt']['input'] for entry in entries}) == len(entries)
    counts = Counter(entry['dataset_name'] for entry in entries)
    return [counts[name] for name in sources]


@pytest.mark.parametrize('sampler_cls', [UniformSampler, WeightedSampler])
@pytest.mark.parametrize(
    ('sizes', 'budget', 'expected'),
    [
        ([5] * 10, 19, [2] * 9 + [1]),
        ([5] * 10, 5, [1] * 5 + [0] * 5),
        ([20, 20, 20], 10, [4, 3, 3]),
        ([20, 20], 10, [5, 5]),
        ([20, 20], 0, [0, 0]),
    ],
)
def test_equal_shares_spread_the_remainder(
    sampler_cls: Type[Sampler], sizes: List[int], budget: int, expected: List[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _sample_counts(sampler_cls, sizes, budget, monkeypatch) == expected


@pytest.mark.parametrize(
    ('weights', 'budget', 'expected'),
    [
        ([2.0, 3.0], 10, [4, 6]),
        ([1.0, 1.0, 2.0], 10, [3, 2, 5]),
        ([0.29, 0.71], 100, [29, 71]),
        ([1.0, 0.0], 7, [7, 0]),
        ([0.0, 1.0, 1.0], 3, [0, 2, 1]),
    ],
)
def test_weighted_quotas_follow_weights(
    weights: List[float], budget: int, expected: List[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _sample_counts(WeightedSampler, [100] * len(weights), budget, monkeypatch, weights) == expected


@pytest.mark.parametrize('sampler_cls', [UniformSampler, WeightedSampler])
def test_zero_quota_skips_dataset_loading(sampler_cls: Type[Sampler], monkeypatch: pytest.MonkeyPatch) -> None:
    schema = CollectionSchema(
        name='index', datasets=[DatasetInfo(name='available', weight=1.0), DatasetInfo(name='unavailable', weight=1.0)]
    )

    def get_data(dataset: DatasetInfo) -> DatasetDict:
        if dataset.name == 'unavailable':
            raise RuntimeError('Dataset unavailable')
        return DatasetDict({'default': MemoryDataset([Sample(input='available sample')])})

    monkeypatch.setattr(DatasetInfo, 'get_data', get_data)

    entries = sampler_cls(schema).sample(1)

    assert [(entry['dataset_name'], entry['prompt']['input']) for entry in entries] == [
        ('available', 'available sample')
    ]
