import json
from types import SimpleNamespace

import pytest

from evalscope.api.registry import get_benchmark


@pytest.mark.parametrize(
    'interval,units,prediction,expected',
    [
        ([9.5, 9.7], ['A', 'Ampere'], '9.6 mA', (0.0, 1.0, 0.0)),
        ([45, 47], ['A', 'Ampere'], '46 kA', (0.0, 1.0, 0.0)),
        ([6, 9], ['mA', 'milliampere'], '7 milliampere', (1.0, 1.0, 1.0)),
        ([9.5, 9.7], ['A', 'Ampere'], '9.6A', (1.0, 1.0, 1.0)),
        ([45, 47], ['A', 'Ampere'], r'Answer: \boxed{46\text{ A}}', (1.0, 1.0, 1.0)),
        ([45, 47], ['A', 'Ampere'], '100A', (0.0, 0.0, 1.0)),
    ],
)
def test_measure_bench_scores_the_unit_as_a_complete_label(interval, units, prediction, expected):
    adapter = get_benchmark('measure_bench')
    task_state = SimpleNamespace(
        metadata={
            'evaluator': 'interval_matching',
            'evaluator_kwargs': json.dumps({'interval': interval, 'units': units}),
        },
    )
    extracted = adapter.extract_answer(prediction, task_state)
    score = adapter.match_score(prediction, extracted, '', task_state)
    actual = tuple(score.value[metric] for metric in ('acc', 'number_acc', 'unit_acc'))
    assert actual == expected
