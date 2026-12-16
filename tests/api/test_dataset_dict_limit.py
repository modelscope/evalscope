import math
from typing import List

import pytest

from evalscope.api.dataset import MemoryDataset, Sample
from evalscope.api.dataset.dataset import DatasetDict


def _build_dataset(subset_sizes: dict) -> MemoryDataset:
    samples: List[Sample] = []
    for subset_key, size in subset_sizes.items():
        for idx in range(size):
            samples.append(Sample(input=f'{subset_key}-{idx}', subset_key=subset_key))
    return MemoryDataset(samples, name='dummy')


def test_from_dataset_float_limit_applies_per_subset() -> None:
    # Regression test for issue #1525: a float limit must be resolved
    # against each subset's own size, not the first subset's size.
    dataset = _build_dataset({'small': 4, 'large': 10})

    dataset_dict = DatasetDict.from_dataset(dataset, subset_list=['small', 'large'], limit=0.5)

    assert len(dataset_dict['small']) == 2  # 4 * 0.5
    assert len(dataset_dict['large']) == 5  # 10 * 0.5, was 2 before the fix


def test_from_dataset_int_limit_applies_per_subset() -> None:
    dataset = _build_dataset({'small': 4, 'large': 10})

    dataset_dict = DatasetDict.from_dataset(dataset, subset_list=['small', 'large'], limit=3)

    assert len(dataset_dict['small']) == 3
    assert len(dataset_dict['large']) == 3


def test_from_dataset_no_limit_keeps_all_samples() -> None:
    dataset = _build_dataset({'small': 4, 'large': 10})

    dataset_dict = DatasetDict.from_dataset(dataset, subset_list=['small', 'large'], limit=None)

    assert len(dataset_dict['small']) == 4
    assert len(dataset_dict['large']) == 10


@pytest.mark.parametrize('limit', [2.5, -1, -0.1, math.nan, math.inf])
def test_from_dataset_rejects_invalid_limits(limit: float | int) -> None:
    dataset = _build_dataset({'small': 4})

    with pytest.raises(ValueError, match='Limit must'):
        DatasetDict.from_dataset(dataset, subset_list=['small'], limit=limit)


@pytest.mark.parametrize(
    'limit, expected',
    [
        (None, 4),
        (0, 0),
        (0.5, 2),
        (1.0, 4),
        (2, 2),
    ],
)
def test_from_dataset_preserves_valid_limit_semantics(limit: float | int | None, expected: int) -> None:
    dataset = _build_dataset({'small': 4})

    dataset_dict = DatasetDict.from_dataset(dataset, subset_list=['small'], limit=limit)

    assert len(dataset_dict['small']) == expected


@pytest.mark.parametrize('subset_sizes', [{'small': 2}, {}])
@pytest.mark.parametrize('repeats', [0, -1, 1.5, True, False, '1', None])
def test_from_dataset_rejects_invalid_repeats(subset_sizes: dict, repeats: object) -> None:
    dataset = _build_dataset(subset_sizes)

    with pytest.raises(ValueError, match='Repeats must be a positive integer'):
        DatasetDict.from_dataset(dataset, subset_list=['small'], repeats=repeats)


@pytest.mark.parametrize('repeats', [1, 3])
@pytest.mark.parametrize('limit', [None, 0.5])
def test_from_dataset_preserves_repeat_groups_and_source(repeats: int, limit: float | None) -> None:
    dataset = _build_dataset({'small': 4, 'large': 6})
    source = [sample.model_copy(deep=True) for sample in dataset]

    dataset_dict = DatasetDict.from_dataset(dataset, subset_list=['small', 'large'], repeats=repeats, limit=limit)

    for subset_key, size in [('small', 4), ('large', 6)]:
        count = size if limit is None else int(size * limit)
        samples = list(dataset_dict[subset_key])
        assert [sample.input for sample in samples] == [
            f'{subset_key}-{index}' for index in range(count) for _ in range(repeats)
        ]
        assert [sample.id for sample in samples] == list(range(count * repeats))
        assert [sample.group_id for sample in samples] == [index for index in range(count) for _ in range(repeats)]
        assert len({id(sample) for sample in samples}) == len(samples)
        assert all(sample is not original for sample in samples for original in dataset)

    assert list(dataset) == source
