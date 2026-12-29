# Copyright (c) Alibaba, Inc. and its affiliates.
"""Regression coverage for raised errors in shared text-to-image scoring."""

from pathlib import Path

import pytest
from PIL import Image

from evalscope.api.benchmark.adapters import text2image_adapter
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import SampleScore
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.constants import ScoreStatus
from evalscope.report import Report


def _adapter(*metrics: str):
    config = TaskConfig(datasets=['general_t2i'], dataset_args={'general_t2i': {'metric_list': list(metrics)}})
    return get_benchmark('general_t2i', config)


def _score(adapter, image: Path, reference: str, sample_id: int) -> SampleScore:
    sample = adapter.record_to_sample({'prompt': 'gray', 'image_path': str(image), 'reference_image_path': reference})
    state = TaskState(model='local', sample=sample)
    score = adapter.match_score('', '', sample.target, state)
    return SampleScore(score=score, sample_id=sample_id, sample_metadata=sample.metadata)


def test_failed_psnr_is_excluded_but_a_real_zero_counts(tmp_path: Path) -> None:
    adapter = _adapter('psnr')
    black, white = tmp_path / 'black.png', tmp_path / 'white.png'
    Image.new('RGB', (32, 32), 'black').save(black)
    Image.new('RGB', (32, 32), 'white').save(white)

    perfect = _score(adapter, black, str(black), 0)
    zero = _score(adapter, black, str(white), 1)
    missing = _score(adapter, black, '', 2)
    broken = _score(adapter, black, str(tmp_path / 'absent.png'), 3)
    assert zero.score.status is ScoreStatus.SUCCESS
    assert zero.score.value == {'psnr': 0.0}
    for failed in (missing, broken):
        assert failed.score.status is ScoreStatus.EXCLUDED
        assert not failed.score.value
        assert failed.score.metadata['metric_errors']['psnr']
    assert 'requires a reference image' in missing.score.metadata['metric_errors']['psnr']
    assert not adapter.aggregate_scores([missing, broken])

    aggregates = adapter.aggregate_scores([perfect, zero, missing, broken])
    report = adapter._on_generate_report({'default': aggregates}, 'local')
    reloaded = Report.model_validate_json(report.model_dump_json())
    assert reloaded.primary_metric.num == 2
    assert reloaded.primary_metric.score == 50.0


def test_failed_metric_preserves_other_results(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    adapter = _adapter('PickScore', 'psnr')
    image = tmp_path / 'gray.png'
    Image.new('RGB', (32, 32), 'gray').save(image)
    get_metric = text2image_adapter.get_metric

    def lookup(name):
        if name == 'PickScore':
            raise RuntimeError('model unavailable')
        return get_metric(name)

    monkeypatch.setattr(text2image_adapter, 'get_metric', lookup)
    result = _score(adapter, image, str(image), 0)
    assert result.score.status is ScoreStatus.DEGRADED
    assert result.score.value == {'psnr': 100.0}
    assert 'model unavailable' in result.score.metadata['metric_errors']['pick_score']
    assert [item.metric_name for item in adapter.aggregate_scores([result])] == ['psnr']


def test_invalid_component_does_not_leave_a_partial_score(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    adapter = _adapter('PickScore')

    class BrokenMetric:
        def __call__(self, image, prompt):
            return {'overall': 0.75, 'detail': None}

    monkeypatch.setattr(text2image_adapter, 'get_metric', lambda name: BrokenMetric)
    result = _score(adapter, tmp_path / 'unused.png', '', 0)
    assert not result.score.value
    assert result.score.status is ScoreStatus.EXCLUDED
    assert 'pick_score' in result.score.metadata['metric_errors']


@pytest.mark.parametrize(
    ('name', 'expected'),
    [
        ('general_t2i', 'v1.1'),
        ('genai_bench', 'v1.1'),
        ('hpdv2', 'v1.1'),
        ('tifa160', 'v1.1'),
        ('longtext_bench', 'v1.1'),
        ('cvtg_2k', 'v1.2'),
    ],
)
def test_shared_t2i_scoring_version(name: str, expected: str) -> None:
    assert get_benchmark(name).benchmark_meta.evaluation_version == expected
