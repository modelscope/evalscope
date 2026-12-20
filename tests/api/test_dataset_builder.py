import math
from typing import Any, ClassVar, Dict, Iterator

import pytest

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.dataset import (
    MemoryDataset,
    Sample,
    build_dataset_dict_from_record_map,
    build_dataset_from_records,
    builder,
    load_local_file_dataset,
    resolve_snapshot_or_local_path,
)
from evalscope.config import TaskConfig


def record_to_sample(record: Dict[str, Any]) -> Sample:
    return Sample(input=str(record['value']), metadata={'value': record['value']})


def test_build_dataset_from_records_applies_limit_repeats_and_reindex() -> None:
    dataset = build_dataset_from_records(
        records=[{'value': 1}, {'value': 2}, {'value': 3}],
        sample_fields=record_to_sample,
        name='subset',
        location='source',
        limit=2,
        repeats=2,
        shuffle=False,
        seed=None,
    )

    assert isinstance(dataset, MemoryDataset)
    assert [sample.input for sample in dataset] == ['1', '1', '2', '2']
    assert [sample.id for sample in dataset] == [0, 1, 2, 3]
    assert [sample.group_id for sample in dataset] == [0, 0, 1, 1]
    assert dataset.name == 'subset'
    assert dataset.location == 'source'


@pytest.mark.parametrize('repeats', [0, -1, 1.5, True, '1'])
def test_build_dataset_from_records_rejects_invalid_repeats(repeats: object) -> None:
    with pytest.raises(ValueError, match='Repeats must be a positive integer'):
        build_dataset_from_records(
            records=[{'value': 1}],
            sample_fields=record_to_sample,
            name='subset',
            location='source',
            limit=None,
            repeats=repeats,
            shuffle=False,
            seed=None,
        )


@pytest.mark.parametrize('records', [[], [{'value': 1}, {'value': 2}]])
@pytest.mark.parametrize('limit', [True, False, '2', [], -1, -0.1, 1.5, math.nan, math.inf])
def test_build_dataset_from_records_rejects_invalid_limits(records: list[dict], limit: object) -> None:
    with pytest.raises(ValueError, match='Limit must'):
        build_dataset_from_records(
            records=records,
            sample_fields=record_to_sample,
            name='subset',
            location=None,
            limit=limit,
            repeats=1,
            shuffle=False,
            seed=None,
        )


@pytest.mark.parametrize('limit', [True, -1])
def test_builder_rejects_invalid_limit_before_reading_records(limit: object) -> None:
    reads: list[int] = []

    def records() -> Iterator[dict]:
        reads.append(1)
        yield {'value': 1}

    with pytest.raises(ValueError, match='Limit must'):
        build_dataset_from_records(
            records=records(),
            sample_fields=record_to_sample,
            name='subset',
            location=None,
            limit=limit,
            repeats=1,
            shuffle=False,
            seed=None,
        )

    assert reads == []


@pytest.mark.parametrize('limit, count', [(None, 4), (0, 0), (0.0, 0), (0.5, 2), (1.0, 4), (2, 2), (9, 4)])
def test_builder_preserves_valid_limit_counts_and_repeat_groups(limit: int | float | None, count: int) -> None:
    dataset = build_dataset_from_records(
        records=[{'value': index} for index in range(4)],
        sample_fields=record_to_sample,
        name='subset',
        location=None,
        limit=limit,
        repeats=2,
        shuffle=False,
        seed=None,
    )

    assert [sample.input for sample in dataset] == [str(index) for index in range(count) for _ in range(2)]
    assert [sample.id for sample in dataset] == list(range(count * 2))
    assert [sample.group_id for sample in dataset] == [index for index in range(count) for _ in range(2)]


def test_build_dataset_from_records_filter_runs_before_reindex() -> None:
    dataset = build_dataset_from_records(
        records=[{'value': 1}, {'value': 2}, {'value': 3}],
        sample_fields=record_to_sample,
        name='subset',
        location=None,
        limit=None,
        repeats=1,
        shuffle=False,
        seed=None,
        filter_func=lambda sample: sample.metadata['value'] != 2,
    )

    assert [sample.input for sample in dataset] == ['1', '3']
    assert [sample.id for sample in dataset] == [0, 1]


def test_build_dataset_dict_from_record_map_uses_stable_shuffle_seed() -> None:
    record_map = {'a': [{'value': idx} for idx in range(6)]}

    first = build_dataset_dict_from_record_map(
        record_map,
        sample_fields=record_to_sample,
        location='source',
        limit=3,
        repeats=1,
        shuffle=True,
        seed=7,
    )
    second = build_dataset_dict_from_record_map(
        record_map,
        sample_fields=record_to_sample,
        location='source',
        limit=3,
        repeats=1,
        shuffle=True,
        seed=7,
    )

    assert [sample.input for sample in first['a']] == [sample.input for sample in second['a']]
    assert [sample.input for sample in first['a']] != ['0', '1', '2']


class DummyAdapter(DefaultDataAdapter):

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        return record_to_sample(record)


def make_adapter(dataset_id: str) -> DummyAdapter:
    return DummyAdapter(
        benchmark_meta=BenchmarkMeta(name='dummy', dataset_id=dataset_id, eval_split='test'),
        task_config=TaskConfig(datasets=['dummy']),
    )


@pytest.mark.parametrize('allow_local_file', [False, True])
def test_resolve_snapshot_or_local_path_uses_adapter_hub(tmp_path, allow_local_file: bool) -> None:
    dataset_dir = tmp_path / 'dataset'
    dataset_dir.mkdir()
    adapter = make_adapter(str(dataset_dir))

    assert resolve_snapshot_or_local_path(adapter, allow_local_file=allow_local_file) == str(dataset_dir.resolve())


def test_resolve_local_file_requires_explicit_opt_in(tmp_path) -> None:
    path = tmp_path / 'collection.jsonl'
    path.write_text('{"value": 1}\n', encoding='utf-8')
    adapter = make_adapter(str(path))

    with pytest.raises(FileNotFoundError, match='Local dataset directory was not found'):
        resolve_snapshot_or_local_path(adapter)
    assert resolve_snapshot_or_local_path(adapter, allow_local_file=True) == str(path.resolve())


def test_resolve_missing_local_path_with_file_opt_in(tmp_path) -> None:
    adapter = make_adapter(str(tmp_path / 'missing.jsonl'))
    adapter.dataset_hub = 'local'
    with pytest.raises(FileNotFoundError, match='missing.jsonl'):
        resolve_snapshot_or_local_path(adapter, allow_local_file=True)


@pytest.mark.parametrize('allow_local_file', [False, True])
def test_resolve_snapshot_passes_effective_revision(monkeypatch, allow_local_file: bool) -> None:
    captured: Dict[str, Any] = {}

    class CapturingDatasetHub:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        def download_snapshot(self, allow_file_pattern=None) -> str:
            captured['allow_file_pattern'] = allow_file_pattern
            return '/tmp/snapshot'

    adapter = DummyAdapter(
        benchmark_meta=BenchmarkMeta(
            name='dummy',
            dataset_id='ms/data',
            hf_dataset_id='hf/data',
            hf_dataset_revision='hf-revision',
            eval_split='test',
        ),
        task_config=TaskConfig(datasets=['dummy'], dataset_hub='huggingface'),
    )
    monkeypatch.setattr(builder, 'DatasetHub', CapturingDatasetHub)

    assert resolve_snapshot_or_local_path(
        adapter, allow_file_pattern='data/*', allow_local_file=allow_local_file,
    ) == '/tmp/snapshot'
    assert captured['data_id_or_path'] == 'hf/data'
    assert captured['data_source'] == 'huggingface'
    assert captured['revision'] == 'hf-revision'
    assert captured['allow_file_pattern'] == 'data/*'


def test_load_local_file_dataset_passes_loader_args(monkeypatch) -> None:
    captured: Dict[str, Any] = {}

    class CapturingLocalDataLoader:
        latest_kwargs: ClassVar[Dict[str, Any]] = {}

        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        def load(self) -> MemoryDataset:
            return MemoryDataset([Sample(input='ok')], name='loaded')

    monkeypatch.setattr(
        'evalscope.api.dataset.builder.LocalDataLoader',
        CapturingLocalDataLoader,
    )

    adapter = make_adapter('/tmp/data')
    dataset = load_local_file_dataset(
        adapter=adapter,
        dataset_path='/tmp/data/file.jsonl',
        subset='test',
        split='validation',
        sample_fields=record_to_sample,
        limit=5,
        repeats=2,
        shuffle=True,
    )

    assert dataset.name == 'loaded'
    assert captured == {
        'data_id_or_path': '/tmp/data/file.jsonl',
        'split': 'validation',
        'subset': 'test',
        'sample_fields': record_to_sample,
        'limit': 5,
        'repeats': 2,
        'shuffle': True,
        'shuffle_choices': None,
        'seed': 42,
    }

    captured.clear()
    load_local_file_dataset(
        adapter=adapter,
        dataset_path='/tmp/data/file.jsonl',
        subset='test',
        split='validation',
        sample_fields=record_to_sample,
        limit=5,
        repeats=2,
        shuffle=False,
        shuffle_choices=True,
    )
    assert captured['shuffle_choices'] is True


def choice_record_to_sample(record: Dict[str, Any]) -> Sample:
    return Sample(input=str(record['value']), choices=['red', 'blue', 'green', 'yellow'], target='A')


def test_build_dataset_from_records_shuffles_choices_when_requested() -> None:
    records = [{'value': 'Which color is shown?'}]
    common = dict(
        records=records,
        sample_fields=choice_record_to_sample,
        name='subset',
        location=None,
        limit=None,
        repeats=1,
        shuffle=False,
        seed=7,
    )

    unshuffled = build_dataset_from_records(**common)[0]
    assert unshuffled.choices == ['red', 'blue', 'green', 'yellow']
    assert unshuffled.target == 'A'

    shuffled = build_dataset_from_records(**common, shuffle_choices=True)[0]
    assert shuffled.choices != ['red', 'blue', 'green', 'yellow']
    assert shuffled.target == chr(65 + shuffled.choices.index('red'))

    rebuilt = build_dataset_from_records(**common, shuffle_choices=True)[0]
    assert rebuilt.choices == shuffled.choices
    assert rebuilt.target == shuffled.target

    explicit_seed = build_dataset_from_records(**common, shuffle_choices=0)[0]
    seeded = build_dataset_from_records(**{**common, 'seed': 0}, shuffle_choices=True)[0]
    assert explicit_seed.choices == seeded.choices
    assert explicit_seed.target == seeded.target
