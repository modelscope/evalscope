"""Refined scores must stay associated with their original task states."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evalscope.api.dataset import Sample
from evalscope.api.evaluator import CacheManager, TaskState
from evalscope.api.metric import SampleScore, Score
from evalscope.evaluator.batch_reviewer import BatchReviewer
from evalscope.utils.io_utils import OutputsStructure


@pytest.mark.parametrize('bad_ids', [(1, 0), (0, 0), (0, 30)])
def test_review_subset_does_not_cache_mismatched_scores(tmp_path, bad_ids):
    states = [
        TaskState(model='fixture', sample=Sample(id=i, input=f'question {i}', target=f'answer {i}')) for i in range(4)
    ]

    def make_score(sample_id):
        return SampleScore(sample_id=sample_id, score=Score(value={'correct': float(sample_id % 2 == 0)}))

    def refine(task_states, sample_scores):
        if task_states[0].sample_id == 0:
            return [make_score(sample_id) for sample_id in bad_ids]
        return sample_scores

    cache = CacheManager(OutputsStructure(str(tmp_path)), 'fixture', 'benchmark')
    benchmark = SimpleNamespace(batch_calculate_metrics=refine, save_metadata=False)
    reviewer = BatchReviewer(benchmark, cache, SimpleNamespace(eval_batch_size=2))
    on_error = Mock()

    try:
        scores = reviewer.review_subset('subset', states, lambda state: make_score(state.sample_id), on_error)
    finally:
        cache.close()

    assert [score.sample_id for score in scores] == [2, 3]
    assert [call.args[0].sample_id for call in on_error.call_args_list] == [0, 1]
    assert all('sample ID' in str(call.args[1]) for call in on_error.call_args_list)
    with open(cache.get_review_cache_path('subset'), encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    assert [(row['index'], row['sample_score']['sample_id']) for row in rows] == [(2, 2), (3, 3)]
