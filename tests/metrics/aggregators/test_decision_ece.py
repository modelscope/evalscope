"""Score calibration uses only observations with a discrete reference."""

import pytest

from evalscope.api.metric import SampleScore
from evalscope.api.metric.decision import decision_score
from evalscope.api.model.decision import DecisionAnswer
from evalscope.metrics.aggregators.decision import DecisionAggregator


@pytest.mark.parametrize(
    ('golds', 'ece_ids'),
    [
        (['2', '0'], [0, 1]),
        (['2', 1.25, '0'], [0, 2]),
        ([1.25], []),
    ],
)
def test_score_ece_uses_discrete_references(golds: list[str | float], ece_ids: list[int]) -> None:
    probabilities = {'0': 0.1, '1': 0.2, '2': 0.7}
    answer = DecisionAnswer(
        type='score', score=1.6, probabilities=probabilities, legend={'0': 'low', '1': 'mid', '2': 'high'}
    )
    samples = [
        SampleScore(
            sample_id=i,
            score=decision_score(answer, gold, list(probabilities), continuous=isinstance(gold, float)),
        )
        for i, gold in enumerate(golds)
    ]

    metrics = {s.metric_name: s for s in DecisionAggregator()(samples)}
    assert metrics['mae'].num == len(golds)
    assert metrics['mae'].ids == list(range(len(golds)))
    if ece_ids:
        ece = metrics['ece']
        # Both discrete predictions have confidence 0.7 and one is correct.
        assert ece.score == pytest.approx(0.2)
        assert ece.num == len(ece_ids)
        assert ece.ids == ece_ids
        assert ece.dimensions == {'kind': 'score', 'levels': 3, 'bins': 10, 'mode': 'top_label'}
    else:
        assert 'ece' not in metrics
