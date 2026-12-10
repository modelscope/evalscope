"""Regression test for #2379: JSONL rows with numeric option values must load.

The documented general_mcq JSONL format is often written with JSON numbers as
option values (common for arithmetic questions). record_to_sample must coerce
them to strings instead of failing Sample validation.
"""

from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig


def _adapter():
    return get_benchmark('general_mcq', TaskConfig(model='mock', datasets=['general_mcq']))


def test_numeric_option_values_are_coerced_to_strings():
    record = {'id': 1, 'question': 'What is 2 + 2?', 'A': 3, 'B': 4, 'C': 5, 'D': 6, 'answer': 'B'}
    sample = _adapter().record_to_sample(record)
    assert sample.choices == ['3', '4', '5', '6']
    assert sample.target == 'B'


def test_float_option_values_are_coerced_to_strings():
    record = {'id': 2, 'question': 'What is 0.5 * 4?', 'A': 2.0, 'B': 1.5, 'C': 4, 'D': 0.5, 'answer': 'A'}
    sample = _adapter().record_to_sample(record)
    assert sample.choices == ['2.0', '1.5', '4', '0.5']


def test_string_options_are_unchanged():
    record = {'id': 3, 'question': 'q', 'A': 'x', 'B': 'y', 'answer': 'A'}
    sample = _adapter().record_to_sample(record)
    assert sample.choices == ['x', 'y']
