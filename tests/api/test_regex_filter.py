"""Occurrence selection should not drop a response or abort an evaluation batch."""

import pytest

from evalscope.api.filter import build_filter_ensemble


@pytest.mark.parametrize('name', ['regex', 'extract'])
@pytest.mark.parametrize(
    'index, expected',
    [
        (1, ['missing', 'missing', '3']),
        (-2, ['missing', 'missing', '2']),
        (-3, ['missing', 'missing', 'missing']),
        (-1, ['missing', '1', '3']),
    ],
)
def test_missing_regex_occurrence_uses_fallback(name: str, index: int, expected: list[str]) -> None:
    options = {'regex_pattern': r'a=(\d+)|b=(\d+)', 'group_select': index, 'fallback': 'missing'}
    extract = build_filter_ensemble(filters={name: options})
    responses = ['no answer', 'a=1', 'a=2 b=3']
    assert extract.apply(responses) == expected
    assert [extract(response) for response in responses] == expected
