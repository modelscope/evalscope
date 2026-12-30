"""Only discrete references participate in fixed-class macro-F1."""

import pytest

from evalscope.api.metric import SampleScore
from evalscope.api.metric.decision import decision_score
from evalscope.api.model.decision import DecisionAnswer
from evalscope.metrics.aggregators.decision import DecisionAggregator


@pytest.mark.parametrize(
    ('golds', 'fixed', 'expected_ids'),
    [
        (['0', '1'], [True, True], [0, 1]),
        (['0', 0.25, '1'], [True, False, True], [0, 2]),
        (['0', 0.25, '1'], [True, False, False], []),
        ([0.25], [True], []),
    ],
    ids=['discrete', 'mixed', 'inconsistent-opt-in', 'continuous'],
)
def test_score_macro_f1_uses_only_fixed_discrete_classes(
    golds: list[str | float], fixed: list[bool], expected_ids: list[int]
) -> None:
    answer = DecisionAnswer(
        type='score', score=0.2, probabilities={'0': 0.8, '1': 0.2}, legend={'0': 'low', '1': 'high'}
    )
    samples = [
        SampleScore(
            sample_id=i,
            score=decision_score(answer, gold, ['0', '1'], continuous=isinstance(gold, float), fixed_classes=fixed[i]),
        )
        for i, gold in enumerate(golds)
    ]

    metrics = {s.metric_name: s for s in DecisionAggregator()(samples)}
    assert metrics['mae'].ids == list(range(len(golds)))
    if not expected_ids:
        assert 'macro_f1' not in metrics
        return

    f1 = metrics['macro_f1']
    # Both predictions are class 0, so the class F1 scores are 2/3 and 0.
    assert f1.score == pytest.approx(1 / 3)
    assert f1.ids == expected_ids
    assert f1.num == len(expected_ids)
    assert f1.dimensions == {'kind': 'score', 'levels': 2}
