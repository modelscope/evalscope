"""OlympiadBench physics questions need their `context`, which the official code puts before the question."""

import pytest

from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig

QUESTION = '(b) Find the period of the motion in <image_1>.'
CONTEXT = 'A bead of mass $m$ slides on a wire.\n\n(a) Find its energy.'


def _sample(**fields):
    adapter = get_benchmark('olympiad_bench', TaskConfig(model='mock_llm', datasets=['olympiad_bench']))
    record = {
        'question': QUESTION,
        'language': 'English',
        'subject': 'Physics',
        'question_type': 'Open-ended',
        'answer_type': 'Numerical',
        'is_multiple_answer': False,
        'final_answer': ['2'],
        **fields,
    }
    return adapter.record_to_sample(record)


@pytest.mark.parametrize('question_type', ['Open-ended', 'Theorem proof'])
def test_physics_context_precedes_the_question(question_type):
    text = _sample(context=CONTEXT, question_type=question_type).input[0].text

    assert f'\n{CONTEXT}\n(b) Find the period of the motion in' in text


@pytest.mark.parametrize('fields', [{'context': None}, {'context': ''}, {}, {'context': CONTEXT, 'subject': 'Math'}])
def test_prompt_is_unchanged_without_a_physics_context(fields):
    text = _sample(**fields).input[0].text

    assert CONTEXT not in text
    assert '\n(b) Find the period of the motion in' in text
