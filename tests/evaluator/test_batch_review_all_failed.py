"""Pass 2 of batch review returns only refined scores: when every preliminary review failed it
returns an empty list (the subset is then skipped), not a list of ``None`` for aggregation."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evalscope.api.metric import SampleScore, Score
from evalscope.evaluator.batch_reviewer import BatchReviewer


def _reviewer(batch_calculate_metrics=None):
    benchmark = SimpleNamespace(batch_calculate_metrics=batch_calculate_metrics)
    return BatchReviewer(benchmark, cache_manager=None, task_config=SimpleNamespace(eval_batch_size=2))


def test_all_reviews_failed_returns_no_scores():
    reviewer = _reviewer()
    assert reviewer._review_task_states(['s0', 's1'], [None, None], on_result=lambda *_: None, on_error=None) == []


def test_failed_reviews_are_left_out():
    reviewer = _reviewer(lambda task_states, sample_scores: list(sample_scores))
    score = SampleScore(score=Score())
    scores = reviewer._review_task_states(['s0', 's1'], [None, score], on_result=lambda *_: None, on_error=None)
    assert scores == [score]


@pytest.mark.parametrize('bad_count', [0, 1, 3])
def test_review_subset_skips_batches_with_wrong_score_count(bad_count):
    valid_scores = [SampleScore(score=Score()) for _ in range(2)]
    benchmark = SimpleNamespace(
        batch_calculate_metrics=Mock(side_effect=[['wrong'] * bad_count, valid_scores]),
        save_metadata=False,
    )
    cache = Mock()
    reviewer = BatchReviewer(benchmark, cache, task_config=SimpleNamespace(eval_batch_size=2))
    on_error = Mock()

    scores = reviewer.review_subset('subset', ['s0', 's1', 's2', 's3'], lambda _: 'preliminary', on_error)

    assert scores == valid_scores
    assert [call.args[0] for call in on_error.call_args_list] == ['s0', 's1']
    assert all(
        f'returned {bad_count} scores for 2 task states' in str(call.args[1]) for call in on_error.call_args_list
    )
    assert [call.kwargs['task_state'] for call in cache.save_review_cache.call_args_list] == ['s2', 's3']
    assert [call.kwargs['sample_score'] for call in cache.save_review_cache.call_args_list] == scores


def test_review_subset_raises_on_wrong_score_count_without_error_handler():
    benchmark = SimpleNamespace(batch_calculate_metrics=Mock(return_value=[]), save_metadata=False)
    cache = Mock()
    reviewer = BatchReviewer(benchmark, cache, task_config=SimpleNamespace(eval_batch_size=2))

    with pytest.raises(ValueError, match='returned 0 scores for 2 task states'):
        reviewer.review_subset('subset', ['s0', 's1'], lambda _: 'preliminary')

    cache.save_review_cache.assert_not_called()
