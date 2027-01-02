# Copyright (c) Alibaba, Inc. and its affiliates.
"""SciCode runs the code inside a response's code block, not the text the model writes around it."""
import ast

import pytest

from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageAssistant, ChatMessageUser
from evalscope.api.model import ModelOutput
from evalscope.benchmarks.scicode.scicode_adapter import SciCodeAdapter
from evalscope.benchmarks.scicode.util import extract_code, get_generated_code


def test_text_around_the_code_block_is_dropped() -> None:
    answers = [
        'Here is the implementation:\n```python\ndef f(x):\n    return x + 1\n```\nIt adds one.',
        '```python\ndef g(x):\n    return f(x) * 2\n```',
    ]
    state = TaskState(
        model='mock',
        sample=Sample(input='q', target='', metadata={'sub_steps': [{}, {}]}, id=0),
        output=ModelOutput.from_content('mock', ''),
        completed=True,
    )
    state.messages = []
    for answer in answers:
        state.messages += [ChatMessageUser(content='step'), ChatMessageAssistant(content=answer)]

    codes = get_generated_code(state)

    assert codes == ['def f(x):\n    return x + 1', 'def g(x):\n    return f(x) * 2']
    ast.parse('\n'.join(codes))  # the script of the last subproblem includes every earlier answer


def test_response_without_fences_is_used_whole() -> None:
    assert extract_code('def f(x):\n    return x\n') == 'def f(x):\n    return x'


@pytest.mark.parametrize(
    'tag',
    ['python', 'Python', 'PYTHON', 'py', 'PY', 'python3', 'Python3', 'py3', 'python3.11'],
)
def test_python_fence_language_aliases(tag: str) -> None:
    response = f'Explanation before.\n```{tag}\n# Background: linear step\ndef f(x):\n    return x + 1\n```\nDone.'
    code = extract_code(response)
    assert code == '# Background: linear step\ndef f(x):\n    return x + 1'
    ast.parse(code)


@pytest.mark.parametrize(
    'preamble',
    [
        'Formatting the response as ```python```:',
        'Formatting the response as ```python```',
        'Below is the ```python block for this subproblem:',
        'The required format\n```python``` is used below:',
        'Below is the\n```python block:',
        'I will write the code in ```python',
    ],
)
def test_inline_fence_mentions_in_prose_do_not_swallow_code_block(preamble: str) -> None:
    response = f'{preamble}\n```Python\ndef f(x):\n    return x + 1\n```'
    assert extract_code(response) == 'def f(x):\n    return x + 1'


def test_python_block_preferred_over_earlier_non_python_or_unlabelled_blocks() -> None:
    with_unlabelled_first = 'Derivation:\n```\ny = x + 1\n```\nImplementation:\n```py\ndef f(x):\n    return x + 1\n```'
    assert extract_code(with_unlabelled_first) == 'def f(x):\n    return x + 1'

    with_bash_before_unlabelled = (
        'Dependency:\n```bash\npip install scipy\n```\nNotes.\n```\ndef f(x):\n    return x + 1\n```'
    )
    assert extract_code(with_bash_before_unlabelled) == 'def f(x):\n    return x + 1'


def test_same_line_code_after_python_fence_tag_is_preserved() -> None:
    assert extract_code('```python x = 1\nprint(x)\n```') == 'x = 1\nprint(x)'
    assert extract_code('```python def f(x):\n    return x + 1\n```') == 'def f(x):\n    return x + 1'
    assert extract_code('```Python def f(x):\n    return x + 1\n```') == 'def f(x):\n    return x + 1'
    assert extract_code('```py x = 1\nprint(x)\n```') == 'x = 1\nprint(x)'
    assert extract_code('```python # Background: step 1\ndef f(x):\n    return x + 1\n```') == (
        '# Background: step 1\ndef f(x):\n    return x + 1'
    )
    assert extract_code('```Python def f(x): return x + 1```') == 'def f(x): return x + 1'


def test_edge_cases_preserve_valid_python() -> None:
    assert extract_code('Solution:\n```Python\ndef f(x):\n    return x + 1') == 'def f(x):\n    return x + 1'
    assert (
        extract_code('Answer: ```python\ndef f(x):\n    return x + 1\n```\nTrailing explanation.')
        == 'def f(x):\n    return x + 1'
    )
    assert (
        extract_code('```python title="step1.py"\ndef f(x):\n    return x + 1\n```\n')
        == 'def f(x):\n    return x + 1'
    )
    assert (
        extract_code('```python {linenos=1}\ndef f(x):\n    return x + 1\n```\n')
        == 'def f(x):\n    return x + 1'
    )
    assert extract_code('```def f(x):\n    return x + 1\n```\nDone.') == 'def f(x):\n    return x + 1'
    assert (
        extract_code('```# Background: step 1\ndef f(x):\n    return x + 1\n```\n')
        == '# Background: step 1\ndef f(x):\n    return x + 1'
    )
    assert extract_code('```x = 1\ndef f(y):\n    return x + y\n```\n') == 'x = 1\ndef f(y):\n    return x + y'
    assert extract_code('Here is code:\n```def f(x): return x + 1```\n') == 'def f(x): return x + 1'

    four_tick = '````python\ndef f(x):\n    """\n    ```\n    doctest\n    ```\n    """\n    return x\n````'
    ast.parse(extract_code(four_tick))

    in_string = '```python\ndef strip_fences(s):\n    return s.replace("```", "")\n```'
    assert extract_code(in_string) == 'def strip_fences(s):\n    return s.replace("```", "")'

    indented = '  ```Python\n  # Background: step note\n  def f(x):\n      return x + 1\n  ```'
    assert extract_code(indented) == '# Background: step note\ndef f(x):\n    return x + 1'

    indented_multiline_str = '  ```python\n  def f():\n      return """\n  keep_two_spaces\n  """\n  ```'
    ns: dict = {}
    exec(extract_code(indented_multiline_str), ns)
    assert ns['f']() == '\n  keep_two_spaces\n  '


def test_earlier_subproblem_fence_variant_does_not_poison_later_subproblems() -> None:
    sub1 = {'step_number': '12.1', 'test_cases': ['assert step1(2) == 3']}
    sub2 = {'step_number': '12.2', 'test_cases': ['assert step2(2) == 6']}
    sample = Sample(input='12', metadata={'required_dependencies': 'import math', 'sub_steps': [sub1, sub2]})
    state = TaskState(
        model='mock',
        sample=sample,
        messages=[
            ChatMessageAssistant(content='Formatting as ```python```:\n```Python\ndef step1(x):\n    return x + 1\n```'),
            ChatMessageAssistant(content='```py\ndef step2(x):\n    return step1(x) * 2\n```'),
        ],
    )
    adapter = object.__new__(SciCodeAdapter)
    composed = adapter._compose_code(sub2, state)
    ast.parse(composed)
