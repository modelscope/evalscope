from functools import partial
from pathlib import Path
from unittest.mock import patch

import nltk
import pytest
from sacrebleu.metrics import BLEU

from evalscope.api.evaluator import TaskState
from evalscope.api.metric import SampleScore, Score
from evalscope.api.metric.semantics import KNOWN_AGGREGATIONS
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.constants import ScoreStatus
from evalscope.report import Report

BLEU_ARGS = {'metric_list': ['bleu'], 'primary_metric': {'name': 'bleu', 'dimensions': {'ngram': 4}}}


@pytest.mark.parametrize(
    ('predictions', 'references', 'bleu4'),
    [
        (['yes', 'one two three four'], ['yes', 'one two three four'], 1.0),
        (['a b c d'] * 3 + ['x ' * 20], ['a b c d'] * 3 + ['w ' * 20], 0.2592905884814557),
        (['x x x x'] * 3 + ['w ' * 20], ['a b c d'] * 3 + ['w ' * 20], 0.7210891219340647),
        (['', 'a b c d'], ['a b c d', 'a b c d'], 0.3678794411714423),
    ],
)
def test_language_pair_corpus_bleu(
    predictions: list[str], references: list[str], bleu4: float, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(nltk, 'word_tokenize', partial(nltk.word_tokenize, preserve_line=True))
    adapter = get_benchmark('wmt24pp', TaskConfig(model='mock', datasets=['wmt24pp'], dataset_args={'wmt24pp': BLEU_ARGS}))
    reviews = []
    for i, (prediction, reference) in enumerate(zip(predictions, references, strict=True)):
        sample = adapter.record_to_sample({'source': 'translate', 'target': reference, 'language_pair': 'en-de_de'})
        sample.id = i
        state = TaskState(model='mock', sample=sample, output=ModelOutput.from_content('mock', prediction), completed=True)
        review = adapter.calculate_metrics(state)
        adapter.batch_calculate_metrics([state], [review])
        reviews.append(SampleScore.model_validate_json(review.model_dump_json()))

    # Other scoring failures must not change the corpus or drop a usable sibling metric.
    reviews[0].score.status = ScoreStatus.DEGRADED
    reviews.append(SampleScore(sample_id=100, score=Score(value={'bert_score': 0.5}, status=ScoreStatus.DEGRADED)))
    reviews.append(SampleScore(sample_id=101, score=Score(status=ScoreStatus.EXCLUDED)))
    with patch.object(nltk, 'word_tokenize', side_effect=LookupError('offline cached review')):
        aggregates = adapter.aggregate_scores(reviews)
    corpus = {a.dimensions['ngram']: a for a in aggregates if a.metric_name == 'bleu'}
    assert corpus[4].score == pytest.approx(bleu4)
    for order, metric in corpus.items():
        expected = BLEU(tokenize='none', max_ngram_order=order).corpus_score(predictions, [references])
        assert metric.score == pytest.approx(expected.score / 100)
        assert metric.aggregation == 'corpus'
        assert metric.ids == list(range(len(predictions)))
        assert metric.num == len(predictions)
        assert metric.num_correct is None
    assert set(corpus) == {1, 2, 3, 4}
    assert next(a for a in aggregates if a.metric_name == 'bert_score').score == 0.5
    report = adapter.generate_report({'en-de_de': aggregates}, 'mock', str(tmp_path))
    path = str(tmp_path / 'wmt24pp.json')
    report.to_json(path)
    loaded = Report.from_json(path)
    reported = next(m for m in loaded.metrics if m.identity.name == 'bleu' and m.identity.dimensions['ngram'] == 4)
    assert reported.identity.aggregation == 'corpus'
    assert reported.identity.aggregation in KNOWN_AGGREGATIONS
    assert reported.score == pytest.approx(bleu4, abs=0.00005)


def test_pre_v13_review_rebuilds_counts_from_filtered_translation_and_target(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nltk, 'word_tokenize', partial(nltk.word_tokenize, preserve_line=True))
    adapter = get_benchmark('wmt24pp', TaskConfig(
        model='mock', datasets=['wmt24pp'], dataset_args={'wmt24pp': BLEU_ARGS}
    ))
    rows = [
        SampleScore(
            sample_id=i, sample_metadata={'target_text': target},
            score=Score(prediction='unfiltered answer', extracted_prediction=target,
                        value={f'bleu-{n}': float(n == 1 or i == 1) for n in range(1, 5)}),
        )
        for i, target in enumerate(['yes', 'one two three four'])
    ]
    corpus = adapter.aggregate_scores(rows)
    assert len(corpus) == 4
    assert all(a.score == 1 and a.num == 2 and a.ids == [0, 1] for a in corpus)
