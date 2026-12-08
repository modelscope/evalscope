import random
from abc import ABC, abstractmethod
from typing import List

from pydantic import BaseModel, Field
from tqdm import tqdm

from evalscope.collections.schema import CollectionSchema, DatasetInfo


class DatasetEntry(BaseModel):
    index: int = 0
    prompt: dict = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list)
    categories: List[str] = Field(default_factory=list)
    task_type: str = ''
    weight: float = 0.0
    dataset_name: str = ''
    subset_name: str = ''


# Define an abstract base class for Samplers
class Sampler(ABC):
    def __init__(self, schema: CollectionSchema):
        self.schema = schema

    @abstractmethod
    def sample(self) -> List[dict]:
        raise NotImplementedError

    def _sample_dataset(self, dataset: DatasetInfo, count: int) -> List[DatasetEntry]:
        if count == 0:
            return []

        all_data: List[DatasetEntry] = []
        data_dict = dataset.get_data()

        # Compute overall count (total items across all subsets)
        total_count = min(count, sum(len(subset_data) for subset_data in data_dict.values()))
        if total_count == 0:
            return []

        for subset_name, subset_data in data_dict.items():
            for sample in subset_data:
                all_data.append(
                    DatasetEntry(
                        prompt=sample.model_dump(exclude_none=True),
                        tags=dataset.tags,
                        categories=dataset.hierarchy,
                        task_type=dataset.task_type,
                        weight=dataset.weight / float(total_count),
                        dataset_name=dataset.name,
                        subset_name=subset_name,
                    )
                )

        sampled_data = random.sample(all_data, k=total_count)
        return sampled_data

    @staticmethod
    def _split_by_shares(shares: List[float], count: int) -> List[int]:
        """Split ``count`` in proportion to ``shares``, giving the rounding remainder to the largest fractions.

        Ties keep schema order, so the last dataset does not absorb the whole remainder.
        """
        if count < 0:
            raise ValueError('Sample count must be nonnegative')
        total = sum(shares)
        if total <= 0:
            return [0] * len(shares)
        exact = [share * count / total for share in shares]
        quotas = [int(value) for value in exact]
        by_fraction = sorted(range(len(shares)), key=lambda i: exact[i] - quotas[i], reverse=True)
        for i in by_fraction[: count - sum(quotas)]:
            quotas[i] += 1
        return quotas

    def _update_index(self, all_data: List[DatasetEntry]) -> List[dict]:
        result = []
        for i, entry in enumerate(all_data):
            entry.index = i
            result.append(entry.model_dump())
        return result


class WeightedSampler(Sampler):
    """
    Weighted sampler, according to the weight of each dataset, sample data from each dataset.
    """

    def sample(self, count: int) -> List[dict]:
        dataset_info_list = self.schema.flatten()
        quotas = self._split_by_shares([dataset.weight for dataset in dataset_info_list], count)
        sampled_data = []
        for dataset, quota in zip(tqdm(dataset_info_list, desc='Sampling data'), quotas):
            sampled_data.extend(self._sample_dataset(dataset, quota))

        return self._update_index(sampled_data)


class UniformSampler(Sampler):
    """
    Uniform sampler, sample data from each dataset with the same number of samples.
    """

    def sample(self, count: int) -> List[dict]:
        dataset_info_list = self.schema.flatten()
        quotas = self._split_by_shares([1.0] * len(dataset_info_list), count)
        sampled_data = []
        for dataset, quota in zip(tqdm(dataset_info_list, desc='Sampling data'), quotas):
            sampled_data.extend(self._sample_dataset(dataset, quota))

        return self._update_index(sampled_data)


class StratifiedSampler(Sampler):
    """
    Stratified sampler, sample data from each dataset according to the number of samples of each dataset.
    """

    @staticmethod
    def _allocate_counts(sizes: List[int], count: int) -> List[int]:
        """Allocate the budget proportionally, covering as many nonempty datasets as possible."""
        if count < 0:
            raise ValueError('Sample count must be nonnegative')
        budget = min(count, sum(sizes))
        quotas = [0] * len(sizes)
        # When coverage is limited, prefer larger datasets, breaking ties in schema order.
        active = sorted((i for i, size in enumerate(sizes) if size), key=sizes.__getitem__, reverse=True)[:budget]
        remaining = budget
        population = sum(sizes[i] for i in active)

        # Give one sample to each dataset whose proportional share would be below one.
        while active and sizes[active[-1]] * remaining < population:
            i = active.pop()
            quotas[i] = 1
            remaining -= 1
            population -= sizes[i]

        remainders = {}
        for i in active:
            quotas[i], remainders[i] = divmod(sizes[i] * remaining, population)
        for i in sorted(active, key=remainders.__getitem__, reverse=True)[: budget - sum(quotas)]:
            quotas[i] += 1
        return quotas

    def sample(self, count: int) -> List[dict]:
        dataset_info_list = self.schema.flatten()
        sizes = [sum(len(subset_data) for subset_data in dataset.get_data().values()) for dataset in dataset_info_list]
        quotas = self._allocate_counts(sizes, count)
        sampled_data = []
        for dataset, quota in zip(tqdm(dataset_info_list, desc='Sampling data'), quotas):
            if quota:
                sampled_data.extend(self._sample_dataset(dataset, quota))
        return self._update_index(sampled_data)


if __name__ == '__main__':
    from evalscope.utils.io_utils import dump_jsonl_data

    schema = CollectionSchema.from_json('outputs/schema.json')
    print(schema.to_dict())
    mixed_data = WeightedSampler(schema).sample(10)
    dump_jsonl_data(mixed_data, 'outputs/weighted_mixed_data.jsonl')

    # mixed_data = UniformSampler(schema, 100).sample()
    # dump_jsonl_data(mixed_data, 'outputs/uniform_mixed_data.jsonl')

    # mixed_data = StratifiedSampler(schema, 100).sample()
    # dump_jsonl_data(mixed_data, 'outputs/stratified_mixed_data.jsonl')
