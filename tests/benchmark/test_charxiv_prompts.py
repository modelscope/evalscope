from typing import Any, List

import pytest

from evalscope.api.messages import ContentText
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.charxiv.utils import get_descriptive_question_text
from evalscope.config import TaskConfig


def descriptive_prompts(**location: Any) -> List[str]:
    record = {
        'image': {'bytes': b'\xff\xd8\xff'},
        'descriptive_q1': 7,
        'descriptive_a1': '60',
        'descriptive_q2': 18,
        'descriptive_a2': '2 by 2',
        **location,
    }
    adapter = get_benchmark('charxiv', TaskConfig(model='m', datasets=['charxiv']))
    samples = adapter.record_to_sample(record)
    return [part.text for sample in samples for part in sample.input[0].content if isinstance(part, ContentText)]


@pytest.mark.parametrize(
    ('row', 'col', 'text_location', 'prefix'),
    [
        (1, 2, None, 'For the subplot at row 1 and column 2, '),
        (3, 1, None, 'For the subplot at row 3 and column 1, '),
        (0, 0, None, 'For the current plot, '),
        (None, None, 'the bottom left subplot', 'For the bottom left subplot, '),
    ],
)
def test_descriptive_question_names_the_subplot_of_its_answer(
    row: Any, col: Any, text_location: Any, prefix: str
) -> None:
    located, layout = descriptive_prompts(subplot_row=row, subplot_col=col, subplot_loc=text_location)

    assert located.startswith(f'{prefix}what is the spatially highest labeled tick on the y-axis?\n')
    # The layout question is about the whole figure and never names a subplot.
    assert layout.startswith('What is the layout of the subplots?\n')


@pytest.mark.parametrize('location', [None, ''])
def test_descriptive_question_without_a_location_asks_about_the_current_plot(location: Any) -> None:
    assert get_descriptive_question_text(7, location).startswith('For the current plot, what is')


@pytest.mark.parametrize(
    ('q_id', 'rule'),
    [
        (4, 'answer based on the axis at the bottom.'),
        (5, 'answer based on the axis at the bottom.'),
        (6, 'based on the axis at the left.'),
        (7, 'based on the axis at the left.'),
        (8, 'answer based on the axis at the bottom.'),
        (9, 'answer based on the axis at the left.'),
        (11, 'Ignore grid lines, tick marks, and any vertical or horizontal auxiliary lines.'),
        (12, 'even if the legend is located outside the plot.'),
        (13, 'even if the legend is located outside the plot.'),
        (14, 'or the legend is not considered relevant to this subplot, answer "Not Applicable".'),
        (15, 'or the legend is not considered relevant to this subplot, answer "Not Applicable".'),
        (17, 'including the case when any axis is shared across multiple subplots.'),
    ],
)
def test_descriptive_question_keeps_the_official_answer_rules(q_id: int, rule: str) -> None:
    assert rule in get_descriptive_question_text(q_id, (1, 2))
