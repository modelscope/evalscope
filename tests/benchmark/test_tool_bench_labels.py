import json

import pytest

from evalscope.benchmarks.tool_bench.utils import calculate_metrics


@pytest.mark.parametrize('separator', ['\n', '\r\n', ' '])
@pytest.mark.parametrize('query', ['Action: pop', 'Action Input: pop'])
@pytest.mark.parametrize(('same_query', 'f1'), [(True, 1.0), (False, 0.5)])
def test_toolbench_scores_labels_within_arguments_as_data(separator: str, query: str, same_query: bool, f1: float) -> None:
    prefix = f'Thought: Search tracks.\nAction: search_for_deezer{separator}Action Input: '
    tools = [{'name': 'search_for_deezer'}]
    reference = prefix + json.dumps({'q': query if same_query else 'pop'})
    prediction = prefix + json.dumps({'q': query})

    metrics = calculate_metrics({'target': reference, 'predictions': prediction, 'tools': tools})

    assert metrics['Act.EM'] == 1.0
    assert metrics['F1'] == f1
    assert metrics['HalluRate'] == 0
    assert metrics['Plan.EM'] == 1.0
