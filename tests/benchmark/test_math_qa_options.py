"""The hosted MathQA options are cut at commas or keep list quotes; the adapter restores the official ones."""

import json

import pytest

from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.math_qa.math_qa_adapter import TRUNCATED_OPTIONS_FILE, repair_choices
from evalscope.config import TaskConfig

COMMA_QUESTION = (
    'in a recent election , james received 0.5 percent of the 2,000 votes cast . to win the election , a candidate '
    'needed to receive more than 50 percent of the vote . how many additional votes would james have needed to win '
    'the election ?'
)


def _record(question, choices, answer):
    return {'question': question, 'choices': choices, 'answer': answer, 'reasoning': ''}


def test_option_cut_at_a_comma_is_restored():
    adapter = get_benchmark('math_qa', TaskConfig(model='mock_llm', datasets=['math_qa']))
    sample = adapter.record_to_sample(_record(COMMA_QUESTION, ['901', '989', '990', '991', '1'], 'D'))

    assert sample.choices == ['901', '989', '990', '991', '1,001']
    assert sample.target == 'D'


def test_list_quotes_are_removed():
    assert repair_choices('q', ["8'", "4 \u03c0'", "4'", "6'", "5']"]) == ['8', '4 \u03c0', '4', '6', '5']


@pytest.mark.parametrize('choices', [['38', '27.675', '30', 'data inadequate', 'none of these'], ["5'", '6', '7', '8', '[9]']])
def test_intact_options_are_unchanged(choices):
    assert repair_choices('q', choices) == choices


def test_every_restored_question_has_five_options():
    options = json.loads(TRUNCATED_OPTIONS_FILE.read_text(encoding='utf-8'))

    assert len(options) == 169
    assert all(len(choices) == 5 and all(choices) for choices in options.values())
