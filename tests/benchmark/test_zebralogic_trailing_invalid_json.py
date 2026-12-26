"""ZebraLogicBench: a trailing non-JSON brace block must not hide an earlier answer."""
import json

from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig

SOLUTION = {'House 1': {'Name': 'Alice', 'Color': 'red'}}
REFERENCE = json.dumps({'header': ['House', 'Name', 'Color'], 'rows': [['1', 'Alice', 'red']]})


def _adapter():
    return get_benchmark('zebralogicbench', TaskConfig(model='mock', datasets=['zebralogicbench']))


def _extract(completion: str) -> str:
    adapter = _adapter()
    state = TaskState(
        model='mock',
        sample=Sample(input='q', target='{}'),
        output=ModelOutput.from_content('mock', completion),
    )
    return adapter.extract_answer(completion, state)


def test_trailing_invalid_brace_block_keeps_earlier_json_object():
    answer = json.dumps({'reasoning': 'done', 'solution': SOLUTION})
    completion = answer + '\nNote: {not json}'

    extracted = _extract(completion)

    assert extracted
    assert json.loads(extracted)['solution'] == SOLUTION


def test_later_valid_json_object_still_wins():
    earlier = json.dumps({'solution': {'House 1': {'Name': 'Bob', 'Color': 'blue'}}})
    later = json.dumps({'reasoning': 'done', 'solution': SOLUTION})
    completion = earlier + '\n' + later + '\n{oops}'

    extracted = _extract(completion)

    assert json.loads(extracted)['solution'] == SOLUTION


def test_only_invalid_brace_blocks_extract_nothing():
    assert _extract('no object here') == ''
    assert _extract('{not json} and {also bad}') == ''


def test_trailing_invalid_brace_block_still_scores_the_answer():
    answer = json.dumps({'reasoning': 'done', 'solution': SOLUTION})
    completion = answer + '\nNote: {not json}'
    adapter = _adapter()
    state = TaskState(
        model='mock',
        sample=Sample(input='q', target=REFERENCE),
        output=ModelOutput.from_content('mock', completion),
    )

    extracted = adapter.extract_answer(completion, state)
    score = adapter.match_score(completion, extracted, REFERENCE, state)

    assert score.value['Solved Puzzle'] == 1
    assert score.value['No answer'] == 0
