# Copyright (c) Alibaba, Inc. and its affiliates.
"""CVTG-2K CLIPScore scoring, optional dependency and report regressions."""

import json
import threading
import time

import pytest

from evalscope.api.evaluator import TaskState
from evalscope.api.metric import SampleScore, SingletonMetric
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.constants import FileConstants, ScoreStatus
from evalscope.metrics.vision import metrics
from evalscope.metrics.vision.metrics import CLIPScore


@pytest.fixture(autouse=True)
def isolated_metric_cache(monkeypatch):
    monkeypatch.setattr(SingletonMetric, '_instances', {})


class _FakeClipModel:
    """Mimic the t2v_metrics CLIPScore wrapper surface with scripted cosine similarities."""

    def __init__(self, similarities=None, failures=None):
        self.similarities = similarities or {}
        self.failures = failures or {}
        self.calls = []

    def __call__(self, images, texts, **kwargs):
        self.calls.append((list(images), list(texts)))
        image = images[0]
        if image in self.failures:
            raise self.failures[image]
        return [[self.similarities.get(image, 0.4)]]


def _cvtg_score(adapter, target, image_path, sample_id=0):
    sample = adapter.record_to_sample({'prompt': target, 'benchmark_type': 'CVTG'})
    sample.metadata[FileConstants.IMAGE_PATH] = image_path
    state = TaskState(model='test', sample=sample)
    return SampleScore(
        score=adapter.match_score('', '', '', state),
        sample_id=sample_id,
        sample_metadata=sample.metadata,
    )


def test_official_clipscore_formula_and_prompt_prefix(monkeypatch):
    model = _FakeClipModel({'positive.png': 0.4, 'negative.png': -0.2})
    monkeypatch.setattr(CLIPScore, '_get_model', lambda self: model)
    metric = CLIPScore(
        model='openai:ViT-L-14-quickgelu',
        prompt_prefix='A photo depicts ',
        score_scale=2.5,
        clip_negative=True,
    )

    assert metric.apply(['positive.png', 'negative.png'], ['a sign', 'a cup']) == pytest.approx([1.0, 0.0])
    assert model.calls == [
        (['positive.png'], ['A photo depicts a sign']),
        (['negative.png'], ['A photo depicts a cup']),
    ]
    assert metric('positive.png', 'a sign') == pytest.approx(1.0)


def test_default_clipscore_keeps_raw_cosine(monkeypatch):
    model = _FakeClipModel({'negative.png': -0.2})
    monkeypatch.setattr(CLIPScore, '_get_model', lambda self: model)

    assert CLIPScore().apply(['negative.png'], ['plain prompt']) == pytest.approx([-0.2])
    assert model.calls == [(['negative.png'], ['plain prompt'])]


def test_empty_and_failed_images_are_excluded(monkeypatch):
    model = _FakeClipModel(
        {'valid.png': 0.2},
        failures={'broken.png': ValueError('cannot decode image')},
    )
    monkeypatch.setattr(CLIPScore, '_get_model', lambda self: model)
    metric = CLIPScore(score_scale=2.5, clip_negative=True)

    results = metric.apply(['', 'broken.png', 'valid.png'], ['empty', 'broken', 'valid'])

    assert results[0].status is ScoreStatus.EXCLUDED
    assert 'requires a generated image path' in results[0].explanation
    assert results[1].status is ScoreStatus.EXCLUDED
    assert 'cannot decode image' in results[1].explanation
    assert results[2] == pytest.approx(0.5)
    assert [image for image, _ in model.calls] == [['broken.png'], ['valid.png']]


@pytest.mark.parametrize('bad_score', [float('nan'), float('inf'), float('-inf')])
def test_non_finite_similarities_are_excluded(monkeypatch, bad_score):
    model = _FakeClipModel({'bad.png': bad_score, 'good.png': 0.2})
    monkeypatch.setattr(CLIPScore, '_get_model', lambda self: model)
    metric = CLIPScore(score_scale=2.5, clip_negative=True)

    results = metric.apply(['bad.png', 'good.png'], ['bad', 'good'])

    assert results[0].status is ScoreStatus.EXCLUDED
    assert 'non-finite similarity' in results[0].explanation
    assert results[1] == pytest.approx(0.5)


def test_mismatched_image_and_text_lists_are_rejected(monkeypatch):
    monkeypatch.setattr(CLIPScore, '_get_model', lambda self: _FakeClipModel())
    with pytest.raises(ValueError, match='one text per image'):
        CLIPScore().apply(['a.png', 'b.png'], ['only one'])


def test_transient_model_load_failure_is_retried(monkeypatch):
    calls = []
    model = _FakeClipModel({'image.png': 0.4})

    def load(self):
        calls.append(self.model_name)
        if len(calls) == 1:
            raise RuntimeError('temporary download failure')
        return model

    monkeypatch.setattr(metrics, 'check_import', lambda *args, **kwargs: True)
    monkeypatch.setattr(CLIPScore, '_load_model', load)
    metric = CLIPScore(model='openai:ViT-L-14-quickgelu', score_scale=2.5, clip_negative=True)

    first = metric.apply(['image.png'], ['prompt'])[0]
    second = metric.apply(['image.png'], ['prompt'])[0]

    assert first.status is ScoreStatus.EXCLUDED
    assert 'temporary download failure' in first.explanation
    assert second == pytest.approx(1.0)
    assert calls == ['openai:ViT-L-14-quickgelu', 'openai:ViT-L-14-quickgelu']


def test_missing_optional_dependency_reports_install_hint(monkeypatch):
    calls = []

    def missing_dependency(module_name, package=None, **kwargs):
        calls.append((module_name, package, kwargs))
        raise ImportError(
            "`torch` not found. Please run `pip install 'evalscope[aigc]'` to use CLIPScore metric."
        )

    monkeypatch.setattr(metrics, 'check_import', missing_dependency)
    metric = CLIPScore(model='openai:ViT-L-14-quickgelu')

    first = metric.apply(['image.png'], ['prompt'])[0]
    second = metric.apply(['image.png'], ['prompt'])[0]

    assert first.status is ScoreStatus.EXCLUDED
    assert second.status is ScoreStatus.EXCLUDED
    assert "pip install 'evalscope[aigc]'" in first.explanation
    assert second.explanation == first.explanation
    assert calls == [
        (
            ['torch', 'open_clip'],
            ['torch', 'open_clip_torch'],
            {'raise_error': True, 'feature_name': 'CLIPScore metric', 'extra': 'aigc'},
        )
    ]


def test_missing_optional_dependency_keeps_ocr_metrics(monkeypatch):
    def missing_dependency(module_name, package=None, **kwargs):
        raise ImportError("`torch` not found. Please run `pip install 'evalscope[aigc]'` to use CLIPScore metric.")

    monkeypatch.setattr(metrics, 'check_import', missing_dependency)
    monkeypatch.setattr(metrics, '_recognize_cvtg_words', lambda path, lang: ['hello'])
    adapter = get_benchmark('cvtg_2k', TaskConfig(model='test', datasets=['cvtg_2k']))

    sample = _cvtg_score(adapter, "sign 'hello'", 'one.png')

    assert sample.score.status is ScoreStatus.DEGRADED
    assert sample.score.value == {'cvtg_word_accuracy': 1.0, 'cvtg_ned': 1.0}
    assert "pip install 'evalscope[aigc]'" in sample.score.metadata['metric_errors']['clipscore']
    aggregate_names = {aggregate.metric_name for aggregate in adapter.aggregate_scores([sample])}
    assert aggregate_names == {'cvtg_word_accuracy', 'cvtg_ned'}


def test_clipscore_coexists_with_ocr_metrics_and_report(monkeypatch):
    model = _FakeClipModel({'image.png': 0.4})
    monkeypatch.setattr(CLIPScore, '_get_model', lambda self: model)
    monkeypatch.setattr(metrics, '_recognize_cvtg_words', lambda path, lang: ['hello'])
    adapter = get_benchmark('cvtg_2k', TaskConfig(model='test', datasets=['cvtg_2k']))

    sample = _cvtg_score(adapter, "sign 'hello'", 'image.png')

    assert sample.score.status is ScoreStatus.SUCCESS
    assert sample.score.value == {'cvtg_word_accuracy': 1.0, 'cvtg_ned': 1.0, 'clipscore': 1.0}
    assert sample.score.metadata['metric_identities']['clipscore'] == {'name': 'clipscore', 'dimensions': {}}
    assert model.calls == [(['image.png'], ["A photo depicts sign 'hello'"])]
    aggregates = {
        aggregate.metric_name + json.dumps(aggregate.dimensions, sort_keys=True): aggregate.score
        for aggregate in adapter.aggregate_scores([sample])
    }
    assert aggregates['clipscore' + json.dumps({'scope': 'overall'}, sort_keys=True)] == 1.0

    report = adapter._on_generate_report({'CVTG': adapter.aggregate_scores([sample])}, 'test')
    assert report.primary_metric_identity.name == 'cvtg_word_accuracy'
    clipscore = next(metric for metric in report.metrics if metric.identity.name == 'clipscore')
    assert clipscore.score == 1.0
    assert clipscore.semantics.semantic_id == 'quality.model_score.unbounded'


def test_clipscore_report_weights_subsets_by_image_count(monkeypatch):
    model = _FakeClipModel({'one.png': 0.4, 'two.png': 0.08, 'three.png': 0.08})
    monkeypatch.setattr(CLIPScore, '_get_model', lambda self: model)
    monkeypatch.setattr(metrics, '_recognize_cvtg_words', lambda path, lang: ['hello'])
    adapter = get_benchmark('cvtg_2k', TaskConfig(model='test', datasets=['cvtg_2k']))
    first = _cvtg_score(adapter, "sign 'hello'", 'one.png', 0)
    second = _cvtg_score(adapter, "sign 'hello'", 'two.png', 1)
    third = _cvtg_score(adapter, "sign 'hello'", 'three.png', 2)

    report = adapter._on_generate_report(
        {
            'CVTG': adapter.aggregate_scores([first]),
            'CVTG-Style': adapter.aggregate_scores([second, third]),
        },
        'test',
    )

    clipscore = next(metric for metric in report.metrics if metric.identity.name == 'clipscore')
    assert clipscore.num == 3
    assert clipscore.score == pytest.approx((1.0 + 0.2 + 0.2) / 3, abs=1e-4)


def test_cvtg_adapter_keeps_official_clipscore_args_when_overridden(monkeypatch):
    adapter = get_benchmark('cvtg_2k', TaskConfig(model='test', datasets=['cvtg_2k']))
    assert adapter.benchmark_meta.evaluation_version == 'v1.1'
    assert adapter.benchmark_meta.primary_metric.name == 'cvtg_word_accuracy'
    assert adapter.get_metric_args('CLIPScore') == {
        'model': 'openai:ViT-L-14-quickgelu',
        'prompt_prefix': 'A photo depicts ',
        'score_scale': 2.5,
        'clip_negative': True,
    }
    partial = get_benchmark(
        'cvtg_2k',
        TaskConfig(
            model='test',
            datasets=['cvtg_2k'],
            dataset_args={
                'cvtg_2k': {
                    'metric_list': [{'CLIPScore': {'device': 'cpu'}}],
                    'primary_metric': {'name': 'clipscore', 'dimensions': {'scope': 'overall'}},
                }
            },
        ),
    )
    assert partial.get_metric_args('CLIPScore') == {
        'model': 'openai:ViT-L-14-quickgelu',
        'prompt_prefix': 'A photo depicts ',
        'score_scale': 2.5,
        'clip_negative': True,
        'device': 'cpu',
    }

    model = _FakeClipModel({'image.png': 0.4})
    monkeypatch.setattr(CLIPScore, '_get_model', lambda self: model)
    monkeypatch.setattr(metrics, '_recognize_cvtg_words', lambda path, lang: ['hello'])
    configured = get_benchmark(
        'cvtg_2k',
        TaskConfig(
            model='test',
            datasets=['cvtg_2k'],
            dataset_args={
                'cvtg_2k': {
                    'metric_list': ['CLIPScore'],
                    'primary_metric': {'name': 'clipscore', 'dimensions': {'scope': 'overall'}},
                }
            },
        ),
    )
    sample = _cvtg_score(configured, "sign 'hello'", 'image.png')
    assert sample.score.value == {'clipscore': 1.0}
    assert model.calls == [(['image.png'], ["A photo depicts sign 'hello'"])]


def test_concurrent_first_scoring_calls_load_model_once(monkeypatch):
    barrier = threading.Barrier(2, timeout=5.0)
    load_calls = 0
    load_lock = threading.Lock()
    fake_model = _FakeClipModel({'a.png': 0.4, 'b.png': 0.2})

    monkeypatch.setattr(metrics, 'check_import', lambda *args, **kwargs: None)

    def slow_load(self):
        nonlocal load_calls
        with load_lock:
            load_calls += 1
        time.sleep(0.05)
        return fake_model

    monkeypatch.setattr(CLIPScore, '_load_model', slow_load)
    metric = CLIPScore(
        model='openai:ViT-L-14-quickgelu',
        prompt_prefix='A photo depicts ',
        score_scale=2.5,
        clip_negative=True,
    )
    results = []
    errors = []

    def worker(image_path: str) -> None:
        try:
            barrier.wait()
            results.append((image_path, metric.apply([image_path], ['prompt'])[0]))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(path,)) for path in ('a.png', 'b.png')]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5.0)
        assert not thread.is_alive()

    assert not errors
    assert dict(results) == {'a.png': pytest.approx(1.0), 'b.png': pytest.approx(0.5)}
    assert load_calls == 1


def test_concurrent_missing_dependency_checks_import_once(monkeypatch):
    barrier = threading.Barrier(2, timeout=5.0)
    import_calls = 0
    calls_lock = threading.Lock()

    def missing_dependency(module_name, package=None, **kwargs):
        nonlocal import_calls
        with calls_lock:
            import_calls += 1
        time.sleep(0.05)
        raise ImportError(
            "`torch` not found. Please run `pip install 'evalscope[aigc]'` to use CLIPScore metric."
        )

    monkeypatch.setattr(metrics, 'check_import', missing_dependency)
    metric = CLIPScore(model='openai:ViT-L-14-quickgelu')
    results = []
    errors = []

    def worker() -> None:
        try:
            barrier.wait()
            results.append(metric.apply(['image.png'], ['prompt'])[0])
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5.0)
        assert not thread.is_alive()

    assert not errors
    assert len(results) == 2
    assert all(item.status is ScoreStatus.EXCLUDED for item in results)
    assert all("pip install 'evalscope[aigc]'" in item.explanation for item in results)
    assert results[0].explanation == results[1].explanation
    assert import_calls == 1
