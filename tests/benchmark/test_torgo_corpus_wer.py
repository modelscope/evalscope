# Copyright (c) Alibaba, Inc. and its affiliates.
"""TORGO reports corpus WER and CER (total edits / total reference words or characters), as jiwer computes them."""
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from datasets import Dataset

from evalscope.api.dataset import Sample
from evalscope.api.dataset.hub import DatasetHub
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import SampleScore
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.metrics.aggregators import METRIC_WEIGHTS_KEY

# One error in a 1-word utterance and a perfect 10-word one: corpus WER is 1 / 11, not mean(1/1, 0).
UTTERANCES = [
    ('yes', 'yet'),
    (
        'the quick brown fox jumps over the lazy sleeping dog',
        'the quick brown fox jumps over the lazy sleeping dog',
    ),
]


@pytest.mark.parametrize(
    ('dataset_hub', 'revision'),
    [
        ('modelscope', '80c98c9bd119b303572cb49e5adfce9dee2df79c'),
        ('huggingface', '2945dcd2dfc28908daaaf7385ad25e2285ad743e'),
    ],
)
def test_torgo_loads_the_intelligibility_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset_hub: str, revision: str
) -> None:
    pytest.importorskip('jiwer')

    def load(hub: DatasetHub, split: str, **kwargs: Any) -> Dataset:
        assert hub.data_id_or_path == 'extraordinarylab/torgo'
        assert hub.revision == revision
        assert split == 'test'
        return Dataset.from_list([
            {'audio': {'bytes': b'wav'}, 'transcript': level, 'intelligibility': level, 'duration': 1.0}
            for level in ('mild', 'moderate', 'severe')
        ])

    monkeypatch.setattr(DatasetHub, 'load', load)
    config = TaskConfig(
        datasets=['torgo'],
        dataset_hub=dataset_hub,
        dataset_dir=str(tmp_path),
        dataset_args={'torgo': {'metric_list': ['wer']}},
    )
    subsets, _ = get_benchmark('torgo', config).load_from_remote()
    for level in ('mild', 'moderate', 'severe'):
        assert [sample.target for sample in subsets[level]] == [level]


def _state(index: int, reference: str, hypothesis: str) -> TaskState:
    return TaskState(
        model='mock',
        sample=Sample(id=index, input='q', target=reference),
        output=ModelOutput.from_content('mock', hypothesis),
        completed=True,
    )


@pytest.mark.parametrize(
    ('utterances', 'expected_wer'),
    [
        (UTTERANCES, 1 / 11),
        ([('', 'hello'), ('yes', 'yes')], 1.0),
        ([('uh', 'hello'), ('yes', 'yes')], 1.0),
        ([('', 'hello')], 1.0),
        ([('', '')], 0.0),
        ([('', ''), ('yes', 'yes')], 0.0),
    ],
    ids=['ordinary', 'empty-reference', 'normalized-empty-reference', 'all-empty', 'silence', 'mixed-silence'],
)
def test_cer_and_wer_pool_edits_over_the_reference(utterances: list[tuple[str, str]], expected_wer: float) -> None:
    jiwer = pytest.importorskip('jiwer')
    from evalscope.metrics.utils.text_normalizer.wer import normalize_text

    adapter = get_benchmark('torgo', TaskConfig(datasets=['torgo'], dataset_args={'torgo': {'metric_list': ['cer', 'wer']}}))
    scores = []
    for index, (reference, hypothesis) in enumerate(utterances):
        state = _state(index, reference, hypothesis)
        score = adapter.calculate_metrics(state).score
        score.value['sem_score'] = float(index)  # added by batch scoring; a similarity, so it stays a plain mean
        scores.append(SampleScore(score=score, sample_id=index))

    results = {agg.metric_name: agg.score for agg in adapter.aggregate_scores(scores)}
    references = [normalize_text(reference, 'en') for reference, _ in utterances]
    hypotheses = [normalize_text(hypothesis, 'en') for _, hypothesis in utterances]
    assert results['wer'] == pytest.approx(expected_wer)
    assert results['wer'] == pytest.approx(jiwer.wer(list(references), list(hypotheses)))
    assert results['cer'] == pytest.approx(jiwer.cer(list(references), list(hypotheses)))
    assert results['sem_score'] == pytest.approx((len(utterances) - 1) / 2)
    assert adapter._benchmark_meta.evaluation_version == 'v1.3'


@pytest.mark.parametrize('metrics', [['wer'], ['cer'], ['cer', 'wer']], ids=['wer-only', 'cer-only', 'both'])
def test_selected_error_rates(metrics: list[str]) -> None:
    pytest.importorskip('jiwer')
    primary = 'wer' if 'wer' in metrics else 'cer'
    args = {'metric_list': metrics}
    if primary == 'cer':
        args['primary_metric'] = primary
    adapter = get_benchmark('torgo', TaskConfig(datasets=['torgo'], dataset_args={'torgo': args}))
    states = [_state(i, reference, 'Hello, WORLD!') for i, reference in enumerate(['hello world', 'hello there'])]
    scores = adapter.batch_calculate_metrics(states, [adapter.calculate_metrics(state) for state in states])

    units = {'wer': 2, 'cer': 11}
    for sample in scores:
        assert set(sample.score.value) == set(metrics)
        assert sample.score.metadata[METRIC_WEIGHTS_KEY] == {name: units[name] for name in metrics}

    aggregates = adapter.aggregate_subset('mild', scores)
    expected = {'wer': 1 / 4, 'cer': 5 / 22}
    rates = {agg.metric_name: agg.score for agg in aggregates}
    assert rates == pytest.approx({name: expected[name] for name in metrics})
    report = adapter.generate_report({'mild': aggregates}, model_name='mock', output_dir='')
    assert report.primary_metric.identity.name == primary
    assert {metric.identity.name for metric in report.metrics} == set(metrics)


def test_sem_score_only_reaches_batch_scoring_without_jiwer(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip('jellyfish')
    monkeypatch.setitem(sys.modules, 'jiwer', None)
    scorer = Mock()
    scorer.apply.return_value = [0.75]
    monkeypatch.setattr('evalscope.metrics.nlp.metrics.SemScore', lambda: scorer)
    args = {'metric_list': ['sem_score'], 'primary_metric': 'sem_score'}
    adapter = get_benchmark('torgo', TaskConfig(datasets=['torgo'], dataset_args={'torgo': args}))
    state = _state(0, 'hello there', 'Hello, WORLD!')
    score = adapter.calculate_metrics(state)
    assert score.score.value == {}
    assert METRIC_WEIGHTS_KEY not in score.score.metadata

    adapter.batch_calculate_metrics([state], [score])
    scorer.apply.assert_called_once_with(['Hello, WORLD!'], ['hello there'])
    assert score.score.value == {'sem_score': 0.75}


@pytest.mark.parametrize('stage', ['init', 'apply'])
def test_sem_score_only_surfaces_scorer_failures(stage: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip('jellyfish')
    factory = Mock()
    failing_call = factory if stage == 'init' else factory.return_value.apply
    failing_call.side_effect = RuntimeError('SemScore failed')
    monkeypatch.setattr('evalscope.metrics.nlp.metrics.SemScore', factory)
    args = {'metric_list': ['sem_score'], 'primary_metric': 'sem_score'}
    state = _state(0, 'hello there', 'hello world')
    with pytest.raises(RuntimeError, match='SemScore failed'):
        adapter = get_benchmark('torgo', TaskConfig(datasets=['torgo'], dataset_args={'torgo': args}))
        adapter.batch_calculate_metrics([state], [adapter.calculate_metrics(state)])
