"""ZebraLogicBench: a puzzle whose answer cannot be parsed still counts toward the cell totals (and
no_answer), and an answer whose JSON has raw newlines in a string value is still read, as in the
official ZeroEval scorer."""
import json

import pytest

from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import SampleScore
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig

REFERENCE = json.dumps({'header': ['House', 'Name', 'Color'], 'rows': [['1', 'Alice', 'red'], ['2', 'Bob', 'blue']]})
SOLVED = (
    '{"reasoning": "Alice is in house 1.\nSo Bob is in house 2.", "solution": '
    '{"House 1": {"Name": "Alice", "Color": "red"}, "House 2": {"Name": "Bob", "Color": "blue"}}}'
)
TRUNCATED = '{"reasoning": "Alice is in house 1, so'


def _score(adapter, completion):
    state = TaskState(
        model='mock',
        sample=Sample(input='q', target=REFERENCE),
        output=ModelOutput.from_content('mock', completion),
    )
    extracted = adapter.extract_answer(completion, state)
    return extracted, SampleScore(score=adapter.match_score(completion, extracted, REFERENCE, state), sample_id=0)


def test_unparsed_answer_counts_and_multiline_json_is_read():
    adapter = get_benchmark('zebralogicbench', TaskConfig(model='mock', datasets=['zebralogicbench']))
    solved_text, solved = _score(adapter, SOLVED)
    truncated_text, truncated = _score(adapter, TRUNCATED)

    assert solved_text  # the raw newline inside "reasoning" no longer makes the JSON unreadable
    assert truncated_text == ''
    agg = {a.metric_name: a.score for a in adapter.aggregate_scores([solved, truncated])}
    assert agg['puzzle_acc'] == 0.5
    assert agg['cell_acc'] == 0.5  # 4 of 8 cells: the unparsed puzzle's cells count as wrong


@pytest.mark.parametrize('bad_cell', [0, False, {'guess': 'Alice'}, None, [], [None], [0], ['wrong', 'Alice']])
def test_invalid_cell_keeps_other_cells_and_size_denominators(bad_cell: object) -> None:
    adapter = get_benchmark('zebralogicbench', TaskConfig(model='mock', datasets=['zebralogicbench']))
    _, solved = _score(adapter, SOLVED)
    table = {
        'House 1': {'Name': bad_cell, 'Color': [' RED ', 'blue']},
        'House 2': {'Name': 'Bob', 'Color': 'blue'},
    }
    _, partial = _score(adapter, json.dumps({'solution': table}))
    assert partial.score.value['Solved Cell'] == 3
    assert partial.score.value['Cell Num'] == 4
    assert partial.score.value['No answer'] == 0
    aggregates = {a.metric_name: (a.score, a.num) for a in adapter.aggregate_scores([solved, partial])}
    assert aggregates['cell_acc'] == (7 / 8, 8)
    assert aggregates['puzzle_acc'] == aggregates['easy_puzzle_acc'] == aggregates['small_puzzle_acc'] == (0.5, 2)


@pytest.mark.parametrize(('solution', 'reasoning', 'correct', 'no_answer'), [
    (7, '', 0, 1),
    (['House 1'], '', 0, 1),
    ({'House 1': None, 'House 2': {'Name': 'Bob', 'Color': 'blue'}}, '', 2, 0),
    ({'House 1': 'Name', 'House 2': {'Name': 'Bob', 'Color': 'blue'}}, '', 2, 0),
    ({'House 1': {'Name': 'Alice', 'Color': 'red'}, 'House 2': {'Name': 'Bob', 'Color': 'blue'}}, 7, 4, 0),
])
def test_malformed_structures_keep_reference_totals(solution: object, reasoning: object, correct: int, no_answer: int) -> None:
    adapter = get_benchmark('zebralogicbench', TaskConfig(model='mock', datasets=['zebralogicbench']))
    _, review = _score(adapter, json.dumps({'solution': solution, 'reasoning': reasoning}))
    counts = review.score.value
    assert counts['Solved Cell'] == correct
    assert counts['Cell Num'] == 4
    assert counts['Solved Puzzle'] == int(correct == 4)
    assert counts['No answer'] == no_answer
    assert counts['Reason Lens'] == 0
