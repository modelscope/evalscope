from pathlib import Path

import pytest

from evalscope.api.metric import AggScore
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig


def test_general_arena_leaderboard_uses_win_rate_and_both_bounds(tmp_path: Path) -> None:
    pytest.importorskip('sklearn')
    params = {'models': [{'name': 'candidate'}, {'name': 'baseline'}], 'baseline': 'baseline'}
    config = TaskConfig(
        model='candidate', datasets=['general_arena'], dataset_args={'general_arena': {'extra_params': params}}
    )
    adapter = get_benchmark('general_arena', config)
    scores = [
        AggScore(metric_name='win_rate', score=0.75, num=8),
        AggScore(metric_name='win_rate_lower', score=0.5, num=8),
        AggScore(metric_name='win_rate_upper', score=0.875, num=8),
    ]

    report = adapter.generate_report({'demo&test@candidate&baseline': scores}, 'candidate', str(tmp_path))

    assert report.primary_metric.identity.key == 'win_rate:identity'
    leaderboard = (tmp_path / 'leaderboard.txt').read_text(encoding='utf-8')
    rows = [line.split(maxsplit=2) for line in leaderboard.splitlines() if line.startswith('candidate')]
    # The same pair appears in the overall, dataset and subset tables.
    assert len(rows) == 3
    for _, rate, interval in rows:
        assert float(rate) == 75.0
        assert interval == '(-25.0 / +12.5)'
