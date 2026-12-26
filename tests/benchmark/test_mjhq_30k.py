# Copyright (c) Alibaba, Inc. and its affiliates.
"""Offline contract tests for the native MJHQ-30K FID adapter."""

import base64
import json
import subprocess
import sys
import threading
import zipfile
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import pytest
import yaml
from PIL import Image

from evalscope.api.evaluator import TaskState
from evalscope.api.metric import MetricIdentity, MetricKind, SampleScore, Score
from evalscope.api.metric.semantics import MetricDirection
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.text2image import mjhq_30k_adapter as mjhq
from evalscope.config import TaskConfig
from evalscope.constants import EvalType, FileConstants, HubType, ModelTask, ScoreStatus
from evalscope.evaluation_versioning import ResolvedBenchmarkSpec, build_benchmark_identity
from evalscope.metrics.semantics import get_semantics_resolver
from evalscope.report import Report
from evalscope.run import run_task


class FakeFID:
    """Capture clean-fid calls and verify the staged directories contain decodable images."""

    def __init__(self, results: Optional[Iterable[float]] = None, error: Optional[Exception] = None) -> None:
        self.results = list(results) if results is not None else [12.5]
        self.error = error
        self.calls: List[Dict[str, Any]] = []

    def compute_fid(self, reference_dir: str, generated_dir: str, **kwargs: Any) -> float:
        reference_files = sorted(Path(reference_dir).glob('*'))
        generated_files = sorted(Path(generated_dir).glob('*'))
        for path in [*reference_files, *generated_files]:
            with Image.open(path) as image:
                image.verify()
        self.calls.append(
            {
                'reference_dir': Path(reference_dir),
                'generated_dir': Path(generated_dir),
                'reference_count': len(reference_files),
                'generated_count': len(generated_files),
                'kwargs': kwargs,
            }
        )
        if self.error is not None:
            raise self.error
        if not self.results:
            return 0.0
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


def _write_image(path: Path, color: Tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image_format = 'JPEG' if path.suffix.lower() in {'.jpg', '.jpeg'} else 'PNG'
    Image.new('RGB', (16, 16), color).save(path, format=image_format)
    return path


def _write_dataset(root: Path, entries: Iterable[Tuple[str, str, str]]) -> None:
    metadata: Dict[str, Dict[str, str]] = {}
    for index, (key, category, prompt) in enumerate(entries):
        metadata[key] = {'category': category, 'prompt': prompt}
        _write_image(root / category / f'{key}.jpg', (index * 17 % 256, index * 31 % 256, 128))
    (root / 'meta_data.json').write_text(json.dumps(metadata), encoding='utf-8')


def _make_adapter(
    tmp_path: Path,
    root: Path,
    *,
    limit: Optional[int | float] = None,
    repeats: int = 1,
    **dataset_args: Any,
) -> Any:
    config = TaskConfig(
        model='test-model',
        datasets=['mjhq_30k'],
        dataset_dir=str(tmp_path / 'cache'),
        limit=limit,
        repeats=repeats,
        dataset_args={'mjhq_30k': {'local_path': str(root), **dataset_args}},
    )
    return get_benchmark('mjhq_30k', config)


def _score_sample(adapter: Any, sample: Any, image_path: Any, sample_id: Optional[int] = None) -> SampleScore:
    sample.metadata[FileConstants.IMAGE_PATH] = image_path
    state = TaskState(model='test', sample=sample)
    score = adapter.match_score('', '', sample.target, state)
    return SampleScore(
        score=score,
        sample_id=sample.id if sample_id is None else sample_id,
        sample_metadata=sample.metadata,
    )


def _load_samples(tmp_path: Path, entries: Iterable[Tuple[str, str, str]], **dataset_args: Any) -> Tuple[Any, List[Any]]:
    root = tmp_path / 'dataset'
    _write_dataset(root, entries)
    adapter = _make_adapter(tmp_path, root, **dataset_args)
    subsets, _ = adapter.load_from_disk()
    samples = [sample for dataset in subsets.values() for sample in dataset]
    return adapter, samples


def _make_generated(directory: Path, count: int) -> List[Path]:
    return [_write_image(directory / f'generated_{index}.png', (index * 40 % 256, 90, 180)) for index in range(count)]


def test_mjhq_registration_and_metadata_contract() -> None:
    adapter = get_benchmark('mjhq_30k')
    meta = adapter.benchmark_meta

    assert meta.name == 'mjhq_30k'
    assert meta.pretty_name == 'MJHQ-30K'
    assert meta.dataset_id == mjhq.OFFICIAL_DATASET_URL
    assert meta.hf_dataset_id == mjhq.OFFICIAL_DATASET_ID
    assert meta.dataset_revision == mjhq.OFFICIAL_DATASET_REVISION
    assert meta.hf_dataset_revision is None
    assert meta.subset_list == list(mjhq.CATEGORIES)
    assert meta.metric_list == ['fid']
    assert meta.primary_metric.name == 'fid'
    assert meta.primary_metric.aggregation == 'corpus'
    assert meta.primary_metric.dimensions == {'scope': 'overall'}
    assert meta.evaluation_version == 'v1.0'

    resolver = get_semantics_resolver()
    identity = MetricIdentity(name='fid', aggregation='corpus', dimensions={'scope': 'overall'})
    resolved = resolver.resolve('mjhq_30k', identity)
    assert not resolved.degraded
    assert resolved.semantics.kind is MetricKind.QUALITY
    assert resolved.semantics.direction is MetricDirection.LOWER_IS_BETTER
    assert resolved.semantics.metric_name == 'FID'

    meta_path = Path(__file__).parents[2] / 'evalscope' / 'benchmarks' / '_meta' / 'mjhq_30k.json'
    persisted = json.loads(meta_path.read_text(encoding='utf-8'))
    assert persisted['meta']['primary_metric'] == {
        'name': 'fid',
        'aggregation': 'corpus',
        'dimensions': {'scope': 'overall'},
    }


def test_import_and_registry_do_not_require_clean_fid() -> None:
    script = """
import importlib.abc
import sys

class BlockCleanFID(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'cleanfid' or fullname.startswith('cleanfid.'):
            raise ModuleNotFoundError("No module named 'cleanfid'", name='cleanfid')
        return None

sys.meta_path.insert(0, BlockCleanFID())
from evalscope.api.registry import get_benchmark

adapter = get_benchmark('mjhq_30k')
print(adapter.benchmark_meta.name)
"""
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().splitlines()[-1] == 'mjhq_30k'


def test_missing_clean_fid_allows_data_loading_but_blocks_inference_with_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / 'dataset'
    _write_dataset(root, [('animals_0', 'animals', 'a cat')])
    adapter = _make_adapter(tmp_path, root, subset_list=['animals'])

    class MissingImport:
        @staticmethod
        def import_module(name: str) -> Any:
            raise ModuleNotFoundError(f"No module named '{name}'", name='cleanfid')

    monkeypatch.setattr(mjhq, 'importlib', MissingImport())
    datasets = adapter.load_dataset()
    sample = next(iter(datasets['animals']))
    assert sample.metadata['prompt'] == 'a cat'
    from evalscope.utils.doc_utils.benchmark_stats import compute_benchmark_statistics

    assert compute_benchmark_statistics(adapter).total_samples == 1
    with pytest.raises(ImportError, match=r"pip install 'evalscope\[mjhq_30k\]'"):
        adapter._on_inference_start(None, sample)


def test_load_subset_filters_category_and_applies_limit_and_reference_pairing(tmp_path: Path) -> None:
    entries = [
        ('animals_0', 'animals', 'animal prompt 0'),
        ('art_0', 'art', 'art prompt 0'),
        ('animals_1', 'animals', 'animal prompt 1'),
        ('animals_2', 'animals', 'animal prompt 2'),
    ]
    root = tmp_path / 'dataset'
    _write_dataset(root, entries)

    adapter = _make_adapter(tmp_path, root, subset_list=['animals'], limit=2, shuffle=False)
    subsets, _ = adapter.load_from_disk()
    samples = list(subsets['animals'])

    assert [sample.metadata['reference_key'] for sample in samples] == ['animals_0', 'animals_1']
    assert [sample.input[0].content for sample in samples] == ['animal prompt 0', 'animal prompt 1']
    assert all(sample.metadata['category'] == 'animals' for sample in samples)
    assert all(sample.target == sample.metadata['reference_image_path'] for sample in samples)
    assert all(Path(sample.metadata['reference_image_path']).is_file() for sample in samples)

    fraction_adapter = _make_adapter(tmp_path, root, subset_list=['animals'], limit=0.5, shuffle=False)
    fraction_subsets, _ = fraction_adapter.load_from_disk()
    assert [sample.metadata['reference_key'] for sample in fraction_subsets['animals']] == ['animals_0']


def test_load_subset_rejects_unknown_subset(tmp_path: Path) -> None:
    root = tmp_path / 'dataset'
    _write_dataset(root, [('animals_0', 'animals', 'a cat')])
    adapter = _make_adapter(tmp_path, root, subset_list=['animals'])

    with pytest.raises(ValueError, match='Unknown MJHQ-30K subset'):
        adapter.load_subset('unknown', object)


def test_remote_source_uses_huggingface_and_downloads_archive_lazily(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata_path = tmp_path / 'meta_data.json'
    metadata_path.write_text(
        json.dumps({f'animals_{index}': {'category': 'animals', 'prompt': f'prompt {index}'} for index in range(2)}),
        encoding='utf-8',
    )
    archive_path = tmp_path / 'mjhq30k_imgs.zip'
    with zipfile.ZipFile(archive_path, 'w') as archive:
        for index in range(2):
            source = _write_image(tmp_path / f'source_{index}.jpg', (index * 50, 20, 200))
            archive.write(source, f'animals/animals_{index}.jpg')

    calls: List[Tuple[str, str, Dict[str, Any]]] = []

    def fake_download(data_id: str, file_path: str, **kwargs: Any) -> str:
        calls.append((data_id, file_path, kwargs))
        if file_path == mjhq.METADATA_FILENAME:
            return str(metadata_path)
        if file_path == mjhq.ARCHIVE_FILENAME:
            return str(archive_path)
        raise AssertionError(file_path)

    monkeypatch.setattr(mjhq, 'download_dataset_file', fake_download)
    config = TaskConfig(
        model='test',
        datasets=['mjhq_30k'],
        dataset_dir=str(tmp_path / 'cache'),
        limit=2,
        dataset_args={'mjhq_30k': {'subset_list': ['animals']}},
    )
    adapter = get_benchmark('mjhq_30k', config)
    subsets, _ = adapter.load_from_disk()
    samples = list(subsets['animals'])
    assert len(calls) == 1
    assert calls[0][0] == mjhq.OFFICIAL_DATASET_ID
    assert calls[0][1] == mjhq.METADATA_FILENAME
    assert calls[0][2]['data_source'] == HubType.HUGGINGFACE
    assert calls[0][2]['revision'] == mjhq.OFFICIAL_DATASET_REVISION
    assert not Path(samples[0].metadata['reference_image_path']).exists()

    fake_fid = FakeFID([7.5])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)
    generated = _make_generated(tmp_path / 'generated', 2)
    scores = [_score_sample(adapter, sample, generated[index], index) for index, sample in enumerate(samples)]
    aggregates = adapter.aggregate_scores(scores)

    assert [call[1] for call in calls] == [mjhq.METADATA_FILENAME, mjhq.ARCHIVE_FILENAME]
    assert calls[1][2]['data_source'] == HubType.HUGGINGFACE
    assert calls[1][2]['revision'] == mjhq.OFFICIAL_DATASET_REVISION
    assert aggregates[0].score == 7.5
    assert Path(samples[0].metadata['reference_image_path']).is_file()


@pytest.mark.parametrize('mixed', [False, True])
def test_replaced_local_archive_refreshes_references(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mixed: bool):
    root = tmp_path / 'local'
    if mixed:
        (root / 'animals').mkdir(parents=True)
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: FakeFID())
    generated = _make_generated(tmp_path / 'generated', 2)
    for shift in (0, 100):
        _, archive = _stub_remote_dataset(root, color_shift=shift)
        adapter = _make_adapter(tmp_path, root, subset_list=['animals'])
        subsets, _ = adapter.load_from_disk()
        samples = list(subsets['animals'])
        adapter.aggregate_scores([_score_sample(adapter, s, generated[i], i) for i, s in enumerate(samples)])
        reference = Path(samples[0].metadata[mjhq.REFERENCE_IMAGE_KEY])
        with zipfile.ZipFile(archive) as source:
            assert reference.read_bytes() == source.read('animals/animals_0.jpg')


def _stub_remote_dataset(tmp_path: Path, color_shift: int = 0) -> Tuple[Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    metadata_path = tmp_path / 'meta_data.json'
    metadata_path.write_text(
        json.dumps({f'animals_{index}': {'category': 'animals', 'prompt': f'prompt {index}'} for index in range(2)}),
        encoding='utf-8',
    )
    archive_path = tmp_path / 'mjhq30k_imgs.zip'
    with zipfile.ZipFile(archive_path, 'w') as archive:
        for index in range(2):
            source = _write_image(
                tmp_path / f'source_{index}.jpg', ((index * 50 + color_shift) % 256, 20, 200)
            )
            archive.write(source, f'animals/animals_{index}.jpg')
    return metadata_path, archive_path


@pytest.mark.parametrize(
    ('case_id', 'dataset_hub', 'arg_overrides', 'expected_spec'),
    [
        (
            'default',
            None,
            {},
            {
                'dataset_id': mjhq.OFFICIAL_DATASET_URL,
                'dataset_hub': HubType.MODELSCOPE,
                'dataset_revision': mjhq.OFFICIAL_DATASET_REVISION,
            },
        ),
        (
            'explicit_hf_pinned',
            HubType.HUGGINGFACE,
            {},
            {
                'dataset_id': mjhq.OFFICIAL_DATASET_ID,
                'dataset_hub': HubType.HUGGINGFACE,
                'dataset_revision': mjhq.OFFICIAL_DATASET_REVISION,
            },
        ),
        (
            'explicit_hf_revision',
            HubType.HUGGINGFACE,
            {'dataset_revision': 'hf-explicit-revision'},
            {
                'dataset_id': mjhq.OFFICIAL_DATASET_ID,
                'dataset_hub': HubType.HUGGINGFACE,
                'dataset_revision': 'hf-explicit-revision',
            },
        ),
        (
            'explicit_hf_hf_dataset_revision',
            HubType.HUGGINGFACE,
            {'hf_dataset_revision': 'hf-direct-revision'},
            {
                'dataset_id': mjhq.OFFICIAL_DATASET_ID,
                'dataset_hub': HubType.HUGGINGFACE,
                'dataset_revision': 'hf-direct-revision',
            },
        ),
        (
            'default_hub_revision',
            None,
            {'dataset_revision': 'default-hub-explicit-revision'},
            {
                'dataset_id': mjhq.OFFICIAL_DATASET_URL,
                'dataset_hub': HubType.MODELSCOPE,
                'dataset_revision': 'default-hub-explicit-revision',
            },
        ),
    ],
)
def test_saved_spec_and_download_invocation_agree_across_source_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_id: str,
    dataset_hub: Optional[str],
    arg_overrides: Dict[str, Any],
    expected_spec: Dict[str, str],
) -> None:
    metadata_path, archive_path = _stub_remote_dataset(tmp_path)
    calls: List[Tuple[str, str, Dict[str, Any]]] = []

    def fake_download(data_id: str, file_path: str, **kwargs: Any) -> str:
        calls.append((data_id, file_path, kwargs))
        if file_path == mjhq.METADATA_FILENAME:
            return str(metadata_path)
        if file_path == mjhq.ARCHIVE_FILENAME:
            return str(archive_path)
        raise AssertionError(file_path)

    monkeypatch.setattr(mjhq, 'download_dataset_file', fake_download)
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: FakeFID([6.5]))
    work_dir = tmp_path / case_id / 'work'
    dataset_args: Dict[str, Any] = {'subset_list': ['animals'], **arg_overrides}
    config_kwargs: Dict[str, Any] = {
        'model': 'test-image-model',
        'model_task': ModelTask.IMAGE_GENERATION,
        'eval_type': EvalType.TEXT2IMAGE,
        'api_key': 'test-key',
        'no_timestamp': True,
        'work_dir': str(work_dir),
        'datasets': ['mjhq_30k'],
        'limit': 2,
        'dataset_dir': str(tmp_path / 'cache'),
        'dataset_args': {'mjhq_30k': dataset_args},
    }
    if dataset_hub is not None:
        config_kwargs['dataset_hub'] = dataset_hub

    with _api_service() as api_url:
        result = run_task(TaskConfig(**config_kwargs, api_url=api_url))

    assert result['mjhq_30k'].score == 6.5
    snapshot = yaml.safe_load((work_dir / 'configs' / 'task_config.yaml').read_text(encoding='utf-8'))
    saved_spec = snapshot['resolved_benchmarks']['mjhq_30k']
    assert {key: saved_spec[key] for key in expected_spec} == expected_spec
    assert snapshot['evaluation_identity']['benchmarks']['mjhq_30k']['fingerprint'].startswith('sha256:')
    assert [call[1] for call in calls] == [mjhq.METADATA_FILENAME, mjhq.ARCHIVE_FILENAME]
    for data_id, _, kwargs in calls:
        assert data_id == mjhq.OFFICIAL_DATASET_ID
        assert kwargs['data_source'] == HubType.HUGGINGFACE
        assert kwargs['revision'] == expected_spec['dataset_revision']


def test_saved_spec_and_local_source_skip_remote_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / 'dataset'
    _write_dataset(root, [('animals_0', 'animals', 'p0'), ('animals_1', 'animals', 'p1')])

    def fail_download(*args: Any, **kwargs: Any) -> str:
        raise AssertionError('local source must not call download_dataset_file')

    monkeypatch.setattr(mjhq, 'download_dataset_file', fail_download)
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: FakeFID([8.5]))
    work_dir = tmp_path / 'work'
    config = TaskConfig(
        model='test-image-model',
        model_task=ModelTask.IMAGE_GENERATION,
        eval_type=EvalType.TEXT2IMAGE,
        api_key='test-key',
        no_timestamp=True,
        work_dir=str(work_dir),
        datasets=['mjhq_30k'],
        limit=2,
        dataset_dir=str(tmp_path / 'cache'),
        dataset_args={'mjhq_30k': {'local_path': str(root), 'subset_list': ['animals']}},
    )
    with _api_service() as api_url:
        config.api_url = api_url
        result = run_task(config)

    assert result['mjhq_30k'].score == 8.5
    snapshot = yaml.safe_load((work_dir / 'configs' / 'task_config.yaml').read_text(encoding='utf-8'))
    saved_spec = snapshot['resolved_benchmarks']['mjhq_30k']
    assert saved_spec['dataset_id'] == str(root)
    assert saved_spec['dataset_hub'] == HubType.MODELSCOPE
    assert saved_spec['dataset_revision'] is None
    assert snapshot['evaluation_identity']['benchmarks']['mjhq_30k']['fingerprint'].startswith('sha256:')


def test_custom_modelscope_source_preserves_hub_and_explicit_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata_path, archive_path = _stub_remote_dataset(tmp_path)
    calls: List[Tuple[str, str, Dict[str, Any]]] = []

    def fake_download(data_id: str, file_path: str, **kwargs: Any) -> str:
        calls.append((data_id, file_path, kwargs))
        return str(metadata_path if file_path == mjhq.METADATA_FILENAME else archive_path)

    monkeypatch.setattr(mjhq, 'download_dataset_file', fake_download)
    config = TaskConfig(
        model='test-image-model',
        model_task=ModelTask.IMAGE_GENERATION,
        eval_type=EvalType.TEXT2IMAGE,
        api_key='test-key',
        dataset_dir=str(tmp_path / 'cache'),
        datasets=['mjhq_30k'],
        limit=2,
        dataset_hub=HubType.MODELSCOPE,
        dataset_args={
            'mjhq_30k': {
                'dataset_id': 'example/MJHQ-30K-mirror',
                'dataset_revision': 'mirror-revision',
                'subset_list': ['animals'],
            }
        },
    )
    adapter = get_benchmark('mjhq_30k', config)
    spec = ResolvedBenchmarkSpec.from_adapter(adapter, config)
    assert (spec.dataset_id, spec.dataset_hub, spec.dataset_revision) == (
        'example/MJHQ-30K-mirror',
        HubType.MODELSCOPE,
        'mirror-revision',
    )
    subsets, _ = adapter.load_from_disk()
    samples = list(subsets['animals'])
    fake_fid = FakeFID([9.5])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)
    generated = _make_generated(tmp_path / 'generated', 2)
    scores = [_score_sample(adapter, sample, generated[index], index) for index, sample in enumerate(samples)]
    aggregates = adapter.aggregate_scores(scores)

    assert aggregates[0].score == 9.5
    assert [call[1] for call in calls] == [mjhq.METADATA_FILENAME, mjhq.ARCHIVE_FILENAME]
    for data_id, _, kwargs in calls:
        assert data_id == 'example/MJHQ-30K-mirror'
        assert kwargs['data_source'] == HubType.MODELSCOPE
        assert kwargs['revision'] == 'mirror-revision'


def test_evaluation_identity_tracks_source_and_revision_overrides(tmp_path: Path) -> None:
    def fingerprint(**config_overrides: Any) -> str:
        config = TaskConfig(
            model='test-image-model',
            model_task=ModelTask.IMAGE_GENERATION,
            eval_type=EvalType.TEXT2IMAGE,
            api_key='test-key',
            datasets=['mjhq_30k'],
            dataset_dir=str(tmp_path / 'cache'),
            **config_overrides,
        )
        adapter = get_benchmark('mjhq_30k', config)
        spec = ResolvedBenchmarkSpec.from_adapter(adapter, config)
        return build_benchmark_identity(spec, adapter.benchmark_meta.evaluation_version, config).fingerprint

    default = fingerprint()
    default_revision = fingerprint(dataset_args={'mjhq_30k': {'dataset_revision': 'rev-x'}})
    hf_revision = fingerprint(
        dataset_hub=HubType.HUGGINGFACE, dataset_args={'mjhq_30k': {'dataset_revision': 'rev-x'}}
    )
    local = fingerprint(dataset_args={'mjhq_30k': {'local_path': str(tmp_path / 'local')}})

    assert len({default, default_revision, hf_revision, local}) == 4


def test_remote_cache_separates_hub_and_mutable_revision_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_root, second_root = tmp_path / 'snap1', tmp_path / 'snap2'
    first_meta, first_archive = _stub_remote_dataset(first_root, color_shift=0)
    second_meta, second_archive = _stub_remote_dataset(second_root, color_shift=100)
    current = {'metadata': first_meta, 'archive': first_archive}

    def fake_download(data_id: str, file_path: str, **kwargs: Any) -> str:
        if file_path == mjhq.METADATA_FILENAME:
            return str(current['metadata'])
        if file_path == mjhq.ARCHIVE_FILENAME:
            return str(current['archive'])
        raise AssertionError(file_path)

    monkeypatch.setattr(mjhq, 'download_dataset_file', fake_download)
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: FakeFID([4.0]))
    cache_dir = tmp_path / 'shared-cache'
    generated = _make_generated(tmp_path / 'generated', 2)

    def load_reference(config: TaskConfig) -> Tuple[Path, bytes]:
        adapter = get_benchmark('mjhq_30k', config)
        subsets, _ = adapter.load_from_disk()
        samples = list(subsets['animals'])
        scores = [_score_sample(adapter, sample, generated[index], index) for index, sample in enumerate(samples)]
        adapter.aggregate_scores(scores)
        reference = Path(samples[0].metadata[mjhq.REFERENCE_IMAGE_KEY])
        return reference, reference.read_bytes()

    mutable_config = TaskConfig(
        model='test-image-model',
        model_task=ModelTask.IMAGE_GENERATION,
        eval_type=EvalType.TEXT2IMAGE,
        api_key='test-key',
        dataset_dir=str(cache_dir),
        datasets=['mjhq_30k'],
        limit=2,
        dataset_args={'mjhq_30k': {'dataset_revision': 'main', 'subset_list': ['animals']}},
    )
    first_reference, first_bytes = load_reference(mutable_config)
    assert first_bytes == zipfile.ZipFile(first_archive).read('animals/animals_0.jpg')

    # Reusing the same mutable revision across snapshots must not pair new metadata with stale references.
    current.update(metadata=second_meta, archive=second_archive)
    second_reference, second_bytes = load_reference(mutable_config)
    assert second_reference != first_reference
    assert second_bytes == zipfile.ZipFile(second_archive).read('animals/animals_0.jpg')

    current.update(metadata=first_meta, archive=first_archive)

    def custom_reference(hub: str) -> Path:
        config = TaskConfig(
            model='test-image-model',
            model_task=ModelTask.IMAGE_GENERATION,
            eval_type=EvalType.TEXT2IMAGE,
            api_key='test-key',
            dataset_dir=str(cache_dir),
            datasets=['mjhq_30k'],
            limit=2,
            dataset_hub=hub,
            dataset_args={
                'mjhq_30k': {
                    'dataset_id': 'example/MJHQ-30K-mirror',
                    'dataset_revision': 'same-revision',
                    'subset_list': ['animals'],
                }
            },
        )
        adapter = get_benchmark('mjhq_30k', config)
        subsets, _ = adapter.load_from_disk()
        return Path(next(iter(subsets['animals'])).metadata[mjhq.REFERENCE_IMAGE_KEY])

    assert custom_reference(HubType.MODELSCOPE) != custom_reference(HubType.HUGGINGFACE)


def test_match_score_excludes_missing_and_corrupt_generated_images(tmp_path: Path) -> None:
    adapter, samples = _load_samples(
        tmp_path, [('animals_0', 'animals', 'a cat')], subset_list=['animals'], limit=1
    )
    sample = samples[0]
    missing_score = _score_sample(adapter, sample, tmp_path / 'missing.png')
    assert missing_score.score.status is ScoreStatus.EXCLUDED
    assert 'valid generated image' in missing_score.score.explanation
    assert missing_score.score.value == {}

    corrupt_path = tmp_path / 'corrupt.png'
    corrupt_path.write_text('not an image', encoding='utf-8')
    corrupt_score = _score_sample(adapter, sample, corrupt_path)
    assert corrupt_score.score.status is ScoreStatus.EXCLUDED

    valid_path = _write_image(tmp_path / 'valid.png', (1, 2, 3))
    valid_score = _score_sample(adapter, sample, valid_path)
    assert valid_score.score.status is ScoreStatus.SUCCESS
    assert valid_score.score.value == {}
    assert valid_score.score.metadata[FileConstants.IMAGE_PATH] == str(valid_path)
    assert valid_score.score.metadata[mjhq.REFERENCE_IMAGE_KEY] == sample.metadata[mjhq.REFERENCE_IMAGE_KEY]


def test_aggregate_fid_uses_cleanfid_on_isolated_staged_dirs_and_excludes_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = [(f'animals_{index}', 'animals', f'prompt {index}') for index in range(3)]
    adapter, samples = _load_samples(tmp_path, entries, subset_list=['animals'], limit=3)
    generated = _make_generated(tmp_path / 'generated', 3)
    scores = [_score_sample(adapter, sample, generated[index], index) for index, sample in enumerate(samples)]
    scores.append(_score_sample(adapter, samples[0], tmp_path / 'missing.png', 99))

    fake_fid = FakeFID([12.25])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)
    monkeypatch.setattr(mjhq, '_resolve_fid_device', lambda: 'cpu')
    aggregates = adapter.aggregate_scores(scores)

    assert len(fake_fid.calls) == 1
    call = fake_fid.calls[0]
    assert call['reference_count'] == 3
    assert call['generated_count'] == 3
    assert call['kwargs']['mode'] == 'clean'
    assert call['kwargs']['use_dataparallel'] is False
    assert call['kwargs']['num_workers'] == 0
    assert call['kwargs']['device'] == 'cpu'
    assert not call['reference_dir'].exists()
    assert not call['generated_dir'].exists()
    assert all(path.is_file() for path in generated)
    assert all(Path(sample.metadata[mjhq.REFERENCE_IMAGE_KEY]).is_file() for sample in samples)

    assert len(aggregates) == 1
    aggregate = aggregates[0]
    assert aggregate.metric_name == 'fid'
    assert aggregate.aggregation == 'corpus'
    assert aggregate.dimensions == {'scope': 'overall'}
    assert aggregate.score == 12.25
    assert aggregate.num == 3
    assert aggregate.ids == [0, 1, 2]
    assert aggregate.metadata == {'generated_count': 3, 'reference_count': 3, 'excluded_samples': 1}


def test_aggregate_fid_deduplicates_references_across_repeats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, samples = _load_samples(
        tmp_path, [('animals_0', 'animals', 'p0'), ('animals_1', 'animals', 'p1')],
        subset_list=['animals'], limit=2, repeats=2,
    )
    generated = _make_generated(tmp_path / 'generated', len(samples))
    scores = [_score_sample(adapter, sample, generated[index], index) for index, sample in enumerate(samples)]
    fake_fid = FakeFID([9.0])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)

    aggregates = adapter.aggregate_scores(scores)

    assert len(samples) == 4
    assert fake_fid.calls[0]['reference_count'] == 2
    assert fake_fid.calls[0]['generated_count'] == 4
    assert aggregates[0].num == 4
    assert aggregates[0].metadata['reference_count'] == 2


def test_aggregate_fid_does_not_score_insufficient_or_invalid_images_as_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, samples = _load_samples(
        tmp_path, [('animals_0', 'animals', 'p0'), ('animals_1', 'animals', 'p1')],
        subset_list=['animals'], limit=2,
    )
    fake_fid = FakeFID([0.0])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)

    one_valid = [_score_sample(adapter, samples[0], _write_image(tmp_path / 'g0.png', (10, 10, 10)), 0)]
    assert adapter.aggregate_scores(one_valid) == []
    invalid = [
        _score_sample(adapter, samples[0], tmp_path / 'missing.png', 0),
        _score_sample(adapter, samples[1], tmp_path / 'missing2.png', 1),
    ]
    assert adapter.aggregate_scores(invalid) == []
    assert fake_fid.calls == []


def test_aggregate_fid_propagates_cleanfid_errors_and_rejects_non_finite_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, samples = _load_samples(
        tmp_path, [('animals_0', 'animals', 'p0'), ('animals_1', 'animals', 'p1')],
        subset_list=['animals'], limit=2,
    )
    generated = _make_generated(tmp_path / 'generated', 2)
    scores = [_score_sample(adapter, sample, generated[index], index) for index, sample in enumerate(samples)]

    failing = FakeFID(error=RuntimeError('CUDA device unavailable'))
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: failing)
    with pytest.raises(RuntimeError, match='MJHQ-30K FID computation failed'):
        adapter.aggregate_scores(scores)

    non_finite = FakeFID([float('nan')])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: non_finite)
    with pytest.raises(ValueError, match='non-finite'):
        adapter.aggregate_scores(scores)


def test_aggregate_fid_raises_for_missing_or_corrupt_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, samples = _load_samples(
        tmp_path, [('animals_0', 'animals', 'p0'), ('animals_1', 'animals', 'p1')],
        subset_list=['animals'], limit=2,
    )
    generated = _make_generated(tmp_path / 'generated', 2)
    scores = [_score_sample(adapter, sample, generated[index], index) for index, sample in enumerate(samples)]
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: FakeFID([1.0]))

    first_reference = Path(samples[0].metadata[mjhq.REFERENCE_IMAGE_KEY])
    first_reference.unlink()
    with pytest.raises(FileNotFoundError, match='reference image not found'):
        adapter.aggregate_scores(scores)

    first_reference.write_text('corrupt', encoding='utf-8')
    with pytest.raises(ValueError, match='reference image is missing or invalid'):
        adapter.aggregate_scores(scores)


def test_local_zip_is_extracted_only_for_selected_references(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / 'dataset'
    root.mkdir()
    metadata = {
        'animals_0': {'category': 'animals', 'prompt': 'prompt 0'},
        'animals_1': {'category': 'animals', 'prompt': 'prompt 1'},
    }
    (root / 'meta_data.json').write_text(json.dumps(metadata), encoding='utf-8')
    archive_path = root / 'mjhq30k_imgs.zip'
    source_images = [_write_image(tmp_path / f'src_{index}.jpg', (index * 70, 30, 60)) for index in range(3)]
    with zipfile.ZipFile(archive_path, 'w') as archive:
        archive.write(source_images[0], 'animals/animals_0.jpg')
        archive.write(source_images[1], 'animals/animals_1.jpg')
        archive.write(source_images[2], 'animals/unused.jpg')

    adapter = _make_adapter(tmp_path, root, subset_list=['animals'], limit=1)
    subsets, _ = adapter.load_from_disk()
    sample = list(subsets['animals'])[0]
    reference_path = Path(sample.metadata[mjhq.REFERENCE_IMAGE_KEY])
    assert reference_path.is_file() is False

    generated = _make_generated(tmp_path / 'generated', 2)
    fake_fid = FakeFID([5.5])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)
    first_score = _score_sample(adapter, sample, generated[0], 0)
    assert adapter.aggregate_scores([first_score]) == []
    assert fake_fid.calls == []
    assert not reference_path.exists()

    second_sample = sample.model_copy(deep=True)
    second_key = 'animals_1'
    second_sample.metadata.update(
        {
            mjhq.REFERENCE_KEY_FIELD: second_key,
            mjhq.REFERENCE_MEMBER_FIELD: f'animals/{second_key}.jpg',
            mjhq.REFERENCE_IMAGE_KEY: str(reference_path.parent / f'{second_key}.jpg'),
        }
    )
    scores = [
        first_score,
        _score_sample(adapter, second_sample, generated[1], 1),
    ]
    aggregates = adapter.aggregate_scores(scores)
    assert aggregates[0].score == 5.5
    assert reference_path.is_file()
    assert (reference_path.parent / f'{second_key}.jpg').is_file()
    assert not (reference_path.parent / 'unused.jpg').exists()
    assert archive_path.is_file()


def test_metadata_rejects_path_traversal_keys_and_unknown_categories(tmp_path: Path) -> None:
    root = tmp_path / 'dataset'
    root.mkdir()
    (root / 'meta_data.json').write_text(
        json.dumps({'../evil': {'category': 'animals', 'prompt': 'bad'}}), encoding='utf-8'
    )
    adapter = _make_adapter(tmp_path, root, subset_list=['animals'], limit=1)
    with pytest.raises(ValueError, match='Invalid MJHQ-30K image key'):
        adapter._records()

    (root / 'meta_data.json').write_text(
        json.dumps({'animals_0': {'category': 'unknown', 'prompt': 'bad'}}), encoding='utf-8'
    )
    other_adapter = _make_adapter(tmp_path, root, subset_list=['animals'], limit=1)
    with pytest.raises(ValueError, match='unknown category'):
        other_adapter._records()


def test_report_computes_overall_fid_across_subsets_and_keeps_lower_is_better_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = [
        ('animals_0', 'animals', 'animal 0'),
        ('animals_1', 'animals', 'animal 1'),
        ('art_0', 'art', 'art 0'),
        ('art_1', 'art', 'art 1'),
    ]
    root = tmp_path / 'dataset'
    _write_dataset(root, entries)
    adapter = _make_adapter(tmp_path, root, subset_list=['animals', 'art'], limit=2)
    subsets, _ = adapter.load_from_disk()
    generated = _make_generated(tmp_path / 'generated', 4)
    animal_scores = [
        _score_sample(adapter, sample, generated[index], index) for index, sample in enumerate(subsets['animals'])
    ]
    art_scores = [
        _score_sample(adapter, sample, generated[index + 2], index + 2) for index, sample in enumerate(subsets['art'])
    ]

    fake_fid = FakeFID([10.0, 20.0, 37.5])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)
    animal_aggregates = adapter.aggregate_subset('animals', animal_scores)
    art_aggregates = adapter.aggregate_subset('art', art_scores)
    report = adapter._on_generate_report(
        {'animals': animal_aggregates, 'art': art_aggregates}, model_name='test-model'
    )

    assert len(fake_fid.calls) == 3
    assert fake_fid.calls[2]['reference_count'] == 4
    assert fake_fid.calls[2]['generated_count'] == 4
    assert report.primary_metric_identity == MetricIdentity(
        name='fid', aggregation='corpus', dimensions={'scope': 'overall'}
    )
    assert report.primary_metric is not None
    assert report.primary_metric.semantics.direction is MetricDirection.LOWER_IS_BETTER
    assert report.primary_metric.semantics.kind is MetricKind.QUALITY
    assert report.score == 37.5
    assert report.primary_metric.num == 4
    assert report.primary_metric.macro_score == 37.5
    assert all(category.score == 37.5 for category in report.primary_metric.categories)
    assert all(category.macro_score == 37.5 for category in report.primary_metric.categories)
    subset_scores = {
        subset.name: subset.score for category in report.primary_metric.categories for subset in category.subsets
    }
    assert subset_scores == {'animals': 10.0, 'art': 20.0}
    reloaded = Report.model_validate_json(report.model_dump_json())
    assert reloaded.score == 37.5
    assert reloaded.primary_metric.semantics.direction is MetricDirection.LOWER_IS_BETTER


def test_report_with_one_subset_does_not_compute_a_second_overall_fid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, samples = _load_samples(
        tmp_path, [('animals_0', 'animals', 'p0'), ('animals_1', 'animals', 'p1')],
        subset_list=['animals'], limit=2,
    )
    generated = _make_generated(tmp_path / 'generated', 2)
    scores = [_score_sample(adapter, sample, generated[index], index) for index, sample in enumerate(samples)]
    fake_fid = FakeFID([8.0])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)

    aggregates = adapter.aggregate_subset('animals', scores)
    report = adapter._on_generate_report({'animals': aggregates}, model_name='test-model')

    assert len(fake_fid.calls) == 1
    assert report.score == 8.0


def test_report_requires_subset_aggregation_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    entries = [
        ('animals_0', 'animals', 'animal 0'),
        ('animals_1', 'animals', 'animal 1'),
        ('art_0', 'art', 'art 0'),
        ('art_1', 'art', 'art 1'),
    ]
    root = tmp_path / 'dataset'
    _write_dataset(root, entries)
    adapter = _make_adapter(tmp_path, root, subset_list=['animals', 'art'], limit=2)
    subsets, _ = adapter.load_from_disk()
    generated = _make_generated(tmp_path / 'generated', 4)
    animal_scores = [
        _score_sample(adapter, sample, generated[index], index) for index, sample in enumerate(subsets['animals'])
    ]
    art_scores = [
        _score_sample(adapter, sample, generated[index + 2], index + 2) for index, sample in enumerate(subsets['art'])
    ]
    fake_fid = FakeFID([10.0, 20.0])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)

    animal_aggregates = adapter.aggregate_scores(animal_scores)
    art_aggregates = adapter.aggregate_scores(art_scores)
    with pytest.raises(ValueError, match='requires image inputs'):
        adapter._on_generate_report({'animals': animal_aggregates, 'art': art_aggregates}, model_name='test-model')


def test_partial_local_extraction_uses_archive_for_missing_categories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / 'dataset'
    root.mkdir()
    metadata = {
        'animals_0': {'category': 'animals', 'prompt': 'animal prompt'},
        'art_0': {'category': 'art', 'prompt': 'art prompt 0'},
        'art_1': {'category': 'art', 'prompt': 'art prompt 1'},
    }
    (root / 'meta_data.json').write_text(json.dumps(metadata), encoding='utf-8')
    local_animal = _write_image(root / 'animals' / 'animals_0.jpg', (1, 2, 3))
    local_animal_bytes = local_animal.read_bytes()
    source_images = [_write_image(tmp_path / f'art_src_{index}.jpg', (index * 80, 40, 90)) for index in range(2)]
    archive_path = root / 'mjhq30k_imgs.zip'
    with zipfile.ZipFile(archive_path, 'w') as archive:
        archive.write(source_images[0], 'art/art_0.jpg')
        archive.write(source_images[1], 'art/art_1.jpg')

    adapter = _make_adapter(tmp_path, root, subset_list=['art'], limit=2)
    subsets, _ = adapter.load_from_disk()
    samples = list(subsets['art'])
    reference_paths = [Path(sample.metadata[mjhq.REFERENCE_IMAGE_KEY]) for sample in samples]
    assert all(not path.exists() for path in reference_paths)
    assert all(not path.is_relative_to(root) for path in reference_paths)

    generated = _make_generated(tmp_path / 'generated', 2)
    fake_fid = FakeFID([6.25])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)
    scores = [_score_sample(adapter, sample, generated[index], index) for index, sample in enumerate(samples)]
    aggregates = adapter.aggregate_scores(scores)

    assert aggregates[0].score == 6.25
    assert all(path.is_file() for path in reference_paths)
    assert not (root / 'art').exists()
    assert local_animal.read_bytes() == local_animal_bytes
    assert not list(reference_paths[0].parents[2].glob('animals/*.jpg'))


def test_safe_destination_rejects_traversal_and_missing_archive_member(tmp_path: Path) -> None:
    root = tmp_path / 'extract'
    root.mkdir()
    for member in (
        '../escape.jpg',
        '/absolute.jpg',
        'animals/../../escape.jpg',
        'unknown/key.jpg',
        'animals/nested/key.jpg',
        'animals\\key.jpg',
        'C:/escape.jpg',
    ):
        with pytest.raises(ValueError, match='Invalid MJHQ-30K archive member'):
            mjhq._safe_destination(root.resolve(), member)

    archive_path = tmp_path / 'archive.zip'
    source = _write_image(tmp_path / 'present.jpg', (5, 6, 7))
    with zipfile.ZipFile(archive_path, 'w') as archive:
        archive.write(source, 'animals/present.jpg')

    with pytest.raises(ValueError, match='Invalid MJHQ-30K archive member'):
        mjhq._extract_zip_members(archive_path, root, ['../escape.jpg'])
    with pytest.raises(ValueError, match='missing member'):
        mjhq._extract_zip_members(archive_path, root, ['animals/missing.jpg'])
    assert not (tmp_path / 'escape.jpg').exists()


def test_corrupt_cached_reference_is_repaired_and_force_redownload_refreshes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / 'dataset'
    root.mkdir()
    metadata = {
        'animals_0': {'category': 'animals', 'prompt': 'prompt 0'},
        'animals_1': {'category': 'animals', 'prompt': 'prompt 1'},
    }
    (root / 'meta_data.json').write_text(json.dumps(metadata), encoding='utf-8')
    source_images = [_write_image(tmp_path / f'src_{index}.jpg', (index * 60, 70, 10)) for index in range(2)]
    archive_path = root / 'mjhq30k_imgs.zip'
    with zipfile.ZipFile(archive_path, 'w') as archive:
        archive.write(source_images[0], 'animals/animals_0.jpg')
        archive.write(source_images[1], 'animals/animals_1.jpg')

    generated = _make_generated(tmp_path / 'generated', 2)
    fake_fid = FakeFID([1.0, 2.0, 3.0])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)

    adapter = _make_adapter(tmp_path, root, subset_list=['animals'], limit=2)
    subsets, _ = adapter.load_from_disk()
    samples = list(subsets['animals'])
    scores = [_score_sample(adapter, sample, generated[index], index) for index, sample in enumerate(samples)]
    first = adapter.aggregate_scores(scores)
    assert first[0].score == 1.0
    reference_zero = Path(samples[0].metadata[mjhq.REFERENCE_IMAGE_KEY])
    original_bytes = reference_zero.read_bytes()

    reference_zero.write_text('corrupt cached image', encoding='utf-8')
    repaired = adapter.aggregate_scores(scores)
    assert repaired[0].score == 2.0
    assert reference_zero.read_bytes() == original_bytes

    different = _write_image(tmp_path / 'different.jpg', (240, 10, 10))
    reference_zero.write_bytes(different.read_bytes())
    assert reference_zero.read_bytes() != original_bytes

    force_adapter = _make_adapter(
        tmp_path, root, subset_list=['animals'], limit=2, force_redownload=True
    )
    force_subsets, _ = force_adapter.load_from_disk()
    force_samples = list(force_subsets['animals'])
    assert Path(force_samples[0].metadata[mjhq.REFERENCE_IMAGE_KEY]) == reference_zero
    force_scores = [
        _score_sample(force_adapter, sample, generated[index], index)
        for index, sample in enumerate(force_samples)
    ]
    refreshed = force_adapter.aggregate_scores(force_scores)
    assert refreshed[0].score == 3.0
    assert reference_zero.read_bytes() == original_bytes


_PNG_1PX = base64.b64decode(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII='
)


class _ImageHandler(BaseHTTPRequestHandler):

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get('Content-Length', '0')))
        body = json.dumps({'created': 1, 'data': [{'b64_json': base64.b64encode(_PNG_1PX).decode()}]}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        pass


@contextmanager
def _api_service() -> Iterator[str]:
    server = ThreadingHTTPServer(('127.0.0.1', 0), _ImageHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f'http://{host}:{port}/v1'
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_evaluator_pipeline_and_cached_review_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / 'dataset'
    _write_dataset(root, [('animals_0', 'animals', 'p0'), ('animals_1', 'animals', 'p1')])
    fake_fid = FakeFID([4.0, 5.0])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)
    work_dir = tmp_path / 'work'
    base_config: Dict[str, Any] = {
        'model': 'test-image-model',
        'model_task': ModelTask.IMAGE_GENERATION,
        'eval_type': EvalType.TEXT2IMAGE,
        'api_key': 'test-key',
        'no_timestamp': True,
        'work_dir': str(work_dir),
        'datasets': ['mjhq_30k'],
        'limit': 2,
        'dataset_dir': str(tmp_path / 'cache'),
        'dataset_args': {'mjhq_30k': {'local_path': str(root), 'subset_list': ['animals']}},
    }
    with _api_service() as api_url:
        first = run_task(TaskConfig(**base_config, api_url=api_url))
        assert first['mjhq_30k'].score == 4.0
        second = run_task(TaskConfig(**base_config, api_url=api_url, use_cache=str(work_dir)))

    assert second['mjhq_30k'].score == 5.0
    assert len(fake_fid.calls) == 2
    assert fake_fid.calls[0]['reference_count'] == 2
    assert fake_fid.calls[0]['generated_count'] == 2
    assert fake_fid.calls[1]['reference_count'] == 2
    assert fake_fid.calls[1]['generated_count'] == 2


def test_report_combines_overall_fid_when_every_subset_has_one_valid_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = [
        ('animals_0', 'animals', 'animal 0'),
        ('art_0', 'art', 'art 0'),
    ]
    root = tmp_path / 'dataset'
    _write_dataset(root, entries)
    adapter = _make_adapter(tmp_path, root, subset_list=['animals', 'art'], limit=1)
    subsets, _ = adapter.load_from_disk()
    generated = _make_generated(tmp_path / 'generated', 2)
    animal_scores = [_score_sample(adapter, sample, generated[0], 0) for sample in subsets['animals']]
    art_scores = [_score_sample(adapter, sample, generated[1], 1) for sample in subsets['art']]
    fake_fid = FakeFID([17.5])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)

    animal_aggregates = adapter.aggregate_subset('animals', animal_scores)
    art_aggregates = adapter.aggregate_subset('art', art_scores)

    assert animal_aggregates == []
    assert art_aggregates == []
    assert fake_fid.calls == []

    report = adapter._on_generate_report(
        {'animals': animal_aggregates, 'art': art_aggregates}, model_name='test-model'
    )

    assert len(fake_fid.calls) == 1
    assert fake_fid.calls[0]['reference_count'] == 2
    assert fake_fid.calls[0]['generated_count'] == 2
    assert report.score == 17.5
    assert report.primary_metric_identity == MetricIdentity(
        name='fid', aggregation='corpus', dimensions={'scope': 'overall'}
    )
    assert report.primary_metric is not None
    assert report.primary_metric.num == 2
    assert report.primary_metric.semantics.direction is MetricDirection.LOWER_IS_BETTER
    table = report.to_dataframe(add_overall_metric=True)
    overall_rows = table[table['Subset'] == 'OVERALL']
    assert len(overall_rows) == 1
    assert overall_rows.iloc[0]['Score'] == 17.5
    assert overall_rows.iloc[0]['Num'] == 2
    reloaded = Report.model_validate_json(report.model_dump_json())
    assert reloaded.score == 17.5
    assert reloaded.num == 2
    assert reloaded.to_dataframe(add_overall_metric=True)['Subset'].tolist() == ['OVERALL']


@pytest.mark.parametrize('second_subset_valid_images', [1, 0])
def test_report_includes_aggregated_insufficient_subset_in_overall_fid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second_subset_valid_images: int
) -> None:
    entries = [
        ('animals_0', 'animals', 'animal 0'),
        ('animals_1', 'animals', 'animal 1'),
        ('art_0', 'art', 'art 0'),
    ]
    root = tmp_path / 'dataset'
    _write_dataset(root, entries)
    adapter = _make_adapter(tmp_path, root, subset_list=['animals', 'art'], limit=2)
    subsets, _ = adapter.load_from_disk()
    generated = _make_generated(tmp_path / 'generated', 3)
    animal_scores = [
        _score_sample(adapter, sample, generated[index], index) for index, sample in enumerate(subsets['animals'])
    ]
    art_image = generated[2] if second_subset_valid_images else tmp_path / 'missing_art.png'
    art_scores = [_score_sample(adapter, sample, art_image, 2) for sample in subsets['art']]
    fake_fid = FakeFID([10.0, 25.0])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)

    animal_aggregates = adapter.aggregate_subset('animals', animal_scores)
    art_aggregates = adapter.aggregate_subset('art', art_scores)

    assert len(animal_aggregates) == 1
    assert art_aggregates == []

    report = adapter._on_generate_report(
        {'animals': animal_aggregates, 'art': art_aggregates}, model_name='test-model'
    )

    expected_images = 2 + second_subset_valid_images
    if second_subset_valid_images:
        assert len(fake_fid.calls) == 2
        assert fake_fid.calls[1]['reference_count'] == expected_images
        assert fake_fid.calls[1]['generated_count'] == expected_images
        assert report.score == 25.0
        assert report.num == expected_images
        assert report.primary_metric is not None
        assert report.primary_metric.num == expected_images
        assert all(category.num == expected_images for category in report.primary_metric.categories)
        table = report.to_dataframe(add_overall_metric=True)
        overall_rows = table[table['Subset'] == 'OVERALL']
        assert len(overall_rows) == 1
        assert overall_rows.iloc[0]['Score'] == 25.0
        assert overall_rows.iloc[0]['Num'] == expected_images
        reloaded = Report.model_validate_json(report.model_dump_json())
        assert reloaded.score == 25.0
        assert reloaded.num == expected_images
        assert reloaded.primary_metric.num == expected_images
        assert all(category.num == expected_images for category in reloaded.primary_metric.categories)
        assert all(category.macro_score == 25.0 for category in reloaded.primary_metric.categories)
        reloaded_table = reloaded.to_dataframe(add_overall_metric=True)
        reloaded_overall = reloaded_table[reloaded_table['Subset'] == 'OVERALL']
        assert len(reloaded_overall) == 1
        assert reloaded_overall.iloc[0]['Score'] == 25.0
        assert reloaded_overall.iloc[0]['Num'] == expected_images
    else:
        assert len(fake_fid.calls) == 1
        assert report.score == 10.0
        assert report.num == 2
        assert report.primary_metric is not None
        assert report.primary_metric.num == 2
    subset_scores = {
        subset.name: subset.score for category in report.primary_metric.categories for subset in category.subsets
    }
    assert subset_scores == {'animals': 10.0}


def test_report_rejects_subset_never_aggregated_even_with_empty_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = [
        ('animals_0', 'animals', 'animal 0'),
        ('animals_1', 'animals', 'animal 1'),
        ('art_0', 'art', 'art 0'),
        ('art_1', 'art', 'art 1'),
    ]
    root = tmp_path / 'dataset'
    _write_dataset(root, entries)
    adapter = _make_adapter(tmp_path, root, subset_list=['animals', 'art'], limit=2)
    subsets, _ = adapter.load_from_disk()
    generated = _make_generated(tmp_path / 'generated', 2)
    animal_scores = [
        _score_sample(adapter, sample, generated[index], index) for index, sample in enumerate(subsets['animals'])
    ]
    fake_fid = FakeFID([10.0])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)

    animal_aggregates = adapter.aggregate_subset('animals', animal_scores)

    with pytest.raises(ValueError, match=r"missing subset\(s\) \['art'\]"):
        adapter._on_generate_report({'animals': animal_aggregates, 'art': []}, model_name='test-model')


def test_single_subset_aggregate_scores_report_does_not_require_subset_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, samples = _load_samples(
        tmp_path,
        [('animals_0', 'animals', 'p0'), ('animals_1', 'animals', 'p1')],
        subset_list=['animals'],
        limit=2,
    )
    generated = _make_generated(tmp_path / 'generated', 2)
    scores = [_score_sample(adapter, sample, generated[index], index) for index, sample in enumerate(samples)]
    fake_fid = FakeFID([9.5])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)

    aggregates = adapter.aggregate_scores(scores)
    report = adapter.generate_report({'animals': aggregates}, model_name='test-model', output_dir=str(tmp_path / 'out'))

    assert report.score == 9.5
    assert len(fake_fid.calls) == 1


def test_report_returns_empty_report_for_insufficient_or_empty_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, samples = _load_samples(
        tmp_path, [('animals_0', 'animals', 'p0')], subset_list=['animals'], limit=1
    )
    generated = _make_generated(tmp_path / 'generated', 1)
    score = _score_sample(adapter, samples[0], generated[0], 0)
    fake_fid = FakeFID([9.5])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)

    assert adapter.aggregate_subset('animals', [score]) == []
    report = adapter._on_generate_report({'animals': []}, model_name='test-model')
    empty_report = adapter._on_generate_report({}, model_name='test-model')

    assert report.metrics == []
    assert report.score is None
    assert empty_report.metrics == []
    assert empty_report.score is None
    assert fake_fid.calls == []


def test_report_lazily_extracts_insufficient_only_references_from_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / 'dataset'
    root.mkdir()
    metadata = {
        'animals_0': {'category': 'animals', 'prompt': 'animal prompt'},
        'art_0': {'category': 'art', 'prompt': 'art prompt'},
    }
    (root / 'meta_data.json').write_text(json.dumps(metadata), encoding='utf-8')
    source_images = [_write_image(tmp_path / f'source_{index}.jpg', (index * 90, 20, 40)) for index in range(2)]
    archive_path = root / 'mjhq30k_imgs.zip'
    with zipfile.ZipFile(archive_path, 'w') as archive:
        archive.write(source_images[0], 'animals/animals_0.jpg')
        archive.write(source_images[1], 'art/art_0.jpg')

    adapter = _make_adapter(tmp_path, root, subset_list=['animals', 'art'], limit=1)
    subsets, _ = adapter.load_from_disk()
    samples = [*subsets['animals'], *subsets['art']]
    reference_paths = [Path(sample.metadata[mjhq.REFERENCE_IMAGE_KEY]) for sample in samples]
    assert all(not path.exists() for path in reference_paths)

    generated = _make_generated(tmp_path / 'generated', 2)
    scores = [_score_sample(adapter, sample, generated[index], index) for index, sample in enumerate(samples)]
    fake_fid = FakeFID([14.0])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)

    animal_scores = [scores[0]]
    art_scores = [scores[1]]
    assert adapter.aggregate_subset('animals', animal_scores) == []
    assert adapter.aggregate_subset('art', art_scores) == []
    assert fake_fid.calls == []
    assert all(not path.exists() for path in reference_paths)

    report = adapter._on_generate_report({'animals': [], 'art': []}, model_name='test-model')

    assert all(path.is_file() for path in reference_paths)
    assert len(fake_fid.calls) == 1
    assert fake_fid.calls[0]['reference_count'] == 2
    assert fake_fid.calls[0]['generated_count'] == 2
    assert report.score == 14.0


def test_report_repairs_and_force_refreshes_insufficient_subset_references(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / 'dataset'
    root.mkdir()
    metadata = {
        'animals_0': {'category': 'animals', 'prompt': 'animal prompt'},
        'art_0': {'category': 'art', 'prompt': 'art prompt'},
    }
    (root / 'meta_data.json').write_text(json.dumps(metadata), encoding='utf-8')
    source_images = [_write_image(tmp_path / f'source_{index}.jpg', (index * 70, 50, 80)) for index in range(2)]
    archive_path = root / 'mjhq30k_imgs.zip'
    with zipfile.ZipFile(archive_path, 'w') as archive:
        archive.write(source_images[0], 'animals/animals_0.jpg')
        archive.write(source_images[1], 'art/art_0.jpg')

    adapter = _make_adapter(tmp_path, root, subset_list=['animals', 'art'], limit=1)
    subsets, _ = adapter.load_from_disk()
    samples = [*subsets['animals'], *subsets['art']]
    generated = _make_generated(tmp_path / 'generated', 2)
    scores = [_score_sample(adapter, sample, generated[index], index) for index, sample in enumerate(samples)]
    reference_paths = [Path(sample.metadata[mjhq.REFERENCE_IMAGE_KEY]) for sample in samples]
    for reference_path in reference_paths:
        reference_path.parent.mkdir(parents=True, exist_ok=True)
        reference_path.write_text('corrupt cached image', encoding='utf-8')
    fake_fid = FakeFID([6.0, 7.0, 8.0, 9.0])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)

    assert adapter.aggregate_subset('animals', [scores[0]]) == []
    assert adapter.aggregate_subset('art', [scores[1]]) == []
    repaired = adapter._on_generate_report({'animals': [], 'art': []}, model_name='test-model')
    assert repaired.score == 6.0
    assert all(path.is_file() for path in reference_paths)
    assert reference_paths[0].read_bytes() == source_images[0].read_bytes()
    assert reference_paths[1].read_bytes() == source_images[1].read_bytes()

    reference_paths[0].unlink()
    revalidated = adapter._on_generate_report({'animals': [], 'art': []}, model_name='test-model')
    assert revalidated.score == 7.0
    assert reference_paths[0].read_bytes() == source_images[0].read_bytes()

    different = _write_image(tmp_path / 'different.jpg', (230, 15, 15))
    reference_paths[0].write_bytes(different.read_bytes())
    force_adapter = _make_adapter(
        tmp_path, root, subset_list=['animals', 'art'], limit=1, force_redownload=True
    )
    force_subsets, _ = force_adapter.load_from_disk()
    force_samples = [*force_subsets['animals'], *force_subsets['art']]
    force_scores = [
        _score_sample(force_adapter, sample, generated[index], index) for index, sample in enumerate(force_samples)
    ]
    assert force_adapter.aggregate_subset('animals', [force_scores[0]]) == []
    assert force_adapter.aggregate_subset('art', [force_scores[1]]) == []
    refreshed = force_adapter._on_generate_report({'animals': [], 'art': []}, model_name='test-model')
    assert refreshed.score == 8.0
    assert reference_paths[0].read_bytes() == source_images[0].read_bytes()

    reference_paths[0].write_bytes(different.read_bytes())
    refreshed_again = force_adapter._on_generate_report({'animals': [], 'art': []}, model_name='test-model')
    assert refreshed_again.score == 9.0
    assert reference_paths[0].read_bytes() == source_images[0].read_bytes()


def test_report_rejects_all_unaggregated_empty_subsets(tmp_path: Path) -> None:
    adapter = _make_adapter(tmp_path, tmp_path, subset_list=['animals', 'art'], limit=1)

    with pytest.raises(ValueError, match=r"missing subset\(s\) \['animals', 'art'\]"):
        adapter._on_generate_report({'animals': [], 'art': []}, model_name='test-model')


def test_evaluator_pipeline_computes_overall_fid_when_each_subset_has_one_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / 'dataset'
    _write_dataset(root, [('animals_0', 'animals', 'p0'), ('art_0', 'art', 'p1')])
    fake_fid = FakeFID([13.5])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)
    work_dir = tmp_path / 'work'
    config = TaskConfig(
        model='test-image-model',
        model_task=ModelTask.IMAGE_GENERATION,
        eval_type=EvalType.TEXT2IMAGE,
        api_key='test-key',
        no_timestamp=True,
        work_dir=str(work_dir),
        datasets=['mjhq_30k'],
        limit=1,
        dataset_dir=str(tmp_path / 'cache'),
        dataset_args={'mjhq_30k': {'local_path': str(root), 'subset_list': ['animals', 'art']}},
    )
    with _api_service() as api_url:
        config.api_url = api_url
        result = run_task(config)

    assert result['mjhq_30k'].score == 13.5
    assert len(fake_fid.calls) == 1
    assert fake_fid.calls[0]['reference_count'] == 2
    assert fake_fid.calls[0]['generated_count'] == 2


def test_evaluator_pipeline_includes_insufficient_subset_in_overall_fid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / 'dataset'
    _write_dataset(
        root,
        [
            ('animals_0', 'animals', 'p0'),
            ('animals_1', 'animals', 'p1'),
            ('art_0', 'art', 'p2'),
        ],
    )
    fake_fid = FakeFID([10.0, 25.0])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)
    work_dir = tmp_path / 'work'
    config = TaskConfig(
        model='test-image-model',
        model_task=ModelTask.IMAGE_GENERATION,
        eval_type=EvalType.TEXT2IMAGE,
        api_key='test-key',
        no_timestamp=True,
        work_dir=str(work_dir),
        datasets=['mjhq_30k'],
        limit=2,
        dataset_dir=str(tmp_path / 'cache'),
        dataset_args={'mjhq_30k': {'local_path': str(root), 'subset_list': ['animals', 'art']}},
    )
    with _api_service() as api_url:
        config.api_url = api_url
        result = run_task(config)

    assert result['mjhq_30k'].score == 25.0
    assert result['mjhq_30k'].num == 3
    assert result['mjhq_30k'].primary_metric.num == 3
    report_file = next((work_dir / 'reports').glob('*/mjhq_30k.json'))
    reloaded = Report.from_json(str(report_file))
    assert reloaded.score == 25.0
    assert reloaded.num == 3
    assert reloaded.primary_metric.num == 3
    reloaded_overall = reloaded.to_dataframe(add_overall_metric=True)
    reloaded_overall = reloaded_overall[reloaded_overall['Subset'] == 'OVERALL']
    assert len(reloaded_overall) == 1
    assert reloaded_overall.iloc[0]['Score'] == 25.0
    assert reloaded_overall.iloc[0]['Num'] == 3
    assert len(fake_fid.calls) == 2
    assert fake_fid.calls[0]['reference_count'] == 2
    assert fake_fid.calls[1]['reference_count'] == 3
    assert fake_fid.calls[1]['generated_count'] == 3


def test_report_repairs_corrupt_sufficient_subset_reference_during_overall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / 'dataset'
    root.mkdir()
    metadata = {
        'animals_0': {'category': 'animals', 'prompt': 'animal 0'},
        'animals_1': {'category': 'animals', 'prompt': 'animal 1'},
        'art_0': {'category': 'art', 'prompt': 'art 0'},
    }
    (root / 'meta_data.json').write_text(json.dumps(metadata), encoding='utf-8')
    source_images = [_write_image(tmp_path / f'src_{index}.jpg', (index * 70, 20, 70)) for index in range(3)]
    archive_path = root / 'mjhq30k_imgs.zip'
    with zipfile.ZipFile(archive_path, 'w') as archive:
        archive.write(source_images[0], 'animals/animals_0.jpg')
        archive.write(source_images[1], 'animals/animals_1.jpg')
        archive.write(source_images[2], 'art/art_0.jpg')

    adapter = _make_adapter(tmp_path, root, subset_list=['animals', 'art'], limit=2)
    subsets, _ = adapter.load_from_disk()
    generated = _make_generated(tmp_path / 'generated', 3)
    animal_scores = [
        _score_sample(adapter, sample, generated[index], index) for index, sample in enumerate(subsets['animals'])
    ]
    art_scores = [
        _score_sample(adapter, sample, generated[index + 2], index + 2) for index, sample in enumerate(subsets['art'])
    ]
    fake_fid = FakeFID([10.0, 25.0])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)

    animal_aggregates = adapter.aggregate_subset('animals', animal_scores)
    art_aggregates = adapter.aggregate_subset('art', art_scores)
    animal_reference = Path(subsets['animals'][0].metadata[mjhq.REFERENCE_IMAGE_KEY])
    original_bytes = animal_reference.read_bytes()
    animal_reference.write_text('corrupt after subset aggregation', encoding='utf-8')

    report = adapter._on_generate_report(
        {'animals': animal_aggregates, 'art': art_aggregates}, model_name='test-model'
    )

    assert report.score == 25.0
    assert report.primary_metric.num == 3
    assert animal_reference.read_bytes() == original_bytes
    assert Path(subsets['art'][0].metadata[mjhq.REFERENCE_IMAGE_KEY]).is_file()
    assert len(fake_fid.calls) == 2
    assert fake_fid.calls[1]['reference_count'] == 3
    assert fake_fid.calls[1]['generated_count'] == 3


def test_report_raises_clearly_for_missing_insufficient_subset_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = [('animals_0', 'animals', 'p0'), ('art_0', 'art', 'p1')]
    root = tmp_path / 'dataset'
    _write_dataset(root, entries)
    adapter = _make_adapter(tmp_path, root, subset_list=['animals', 'art'], limit=1)
    subsets, _ = adapter.load_from_disk()
    samples = [*subsets['animals'], *subsets['art']]
    generated = _make_generated(tmp_path / 'generated', 2)
    scores = [_score_sample(adapter, sample, generated[index], index) for index, sample in enumerate(samples)]
    fake_fid = FakeFID([12.0])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)

    assert adapter.aggregate_subset('animals', [scores[0]]) == []
    assert adapter.aggregate_subset('art', [scores[1]]) == []
    Path(samples[1].metadata[mjhq.REFERENCE_IMAGE_KEY]).unlink()

    with pytest.raises(FileNotFoundError, match='reference image not found'):
        adapter._on_generate_report({'animals': [], 'art': []}, model_name='test-model')
    assert fake_fid.calls == []


def test_evaluator_pipeline_returns_empty_report_when_all_subsets_are_insufficient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / 'dataset'
    _write_dataset(root, [('animals_0', 'animals', 'p0')])
    fake_fid = FakeFID([13.5])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)
    work_dir = tmp_path / 'work'
    config = TaskConfig(
        model='test-image-model',
        model_task=ModelTask.IMAGE_GENERATION,
        eval_type=EvalType.TEXT2IMAGE,
        api_key='test-key',
        no_timestamp=True,
        work_dir=str(work_dir),
        datasets=['mjhq_30k'],
        limit=1,
        dataset_dir=str(tmp_path / 'cache'),
        dataset_args={'mjhq_30k': {'local_path': str(root), 'subset_list': ['animals']}},
    )
    with _api_service() as api_url:
        config.api_url = api_url
        result = run_task(config)

    assert result['mjhq_30k'].metrics == []
    assert result['mjhq_30k'].score is None
    assert fake_fid.calls == []


def test_evaluator_pipeline_handles_subset_with_no_sample_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / 'dataset'
    _write_dataset(
        root,
        [
            ('animals_0', 'animals', 'p0'),
            ('animals_1', 'animals', 'p1'),
            ('art_0', 'art', 'p2'),
        ],
    )
    fake_fid = FakeFID([10.0])
    monkeypatch.setattr(mjhq, '_load_cleanfid', lambda: fake_fid)
    original_calculate_metrics = mjhq.MJHQ30KAdapter.calculate_metrics

    def calculate_metrics(self: Any, task_state: Any) -> Any:
        if (task_state.metadata or {}).get('category') == 'art':
            raise RuntimeError('art review failed')
        return original_calculate_metrics(self, task_state)

    monkeypatch.setattr(mjhq.MJHQ30KAdapter, 'calculate_metrics', calculate_metrics)
    work_dir = tmp_path / 'work'
    config = TaskConfig(
        model='test-image-model',
        model_task=ModelTask.IMAGE_GENERATION,
        eval_type=EvalType.TEXT2IMAGE,
        api_key='test-key',
        no_timestamp=True,
        work_dir=str(work_dir),
        datasets=['mjhq_30k'],
        limit=2,
        ignore_errors=True,
        dataset_dir=str(tmp_path / 'cache'),
        dataset_args={'mjhq_30k': {'local_path': str(root), 'subset_list': ['animals', 'art']}},
    )
    with _api_service() as api_url:
        config.api_url = api_url
        result = run_task(config)

    assert result['mjhq_30k'].score == 10.0
    assert result['mjhq_30k'].primary_metric.num == 2
    assert len(fake_fid.calls) == 1
    assert fake_fid.calls[0]['reference_count'] == 2
