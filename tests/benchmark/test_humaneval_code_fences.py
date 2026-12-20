# Copyright (c) Alibaba, Inc. and its affiliates.
import pytest

from evalscope.benchmarks.humaneval.humaneval_adapter import HumanevalAdapter
from evalscope.benchmarks.humanevalplus.humanevalplus_adapter import HumanevalplusAdapter


@pytest.mark.parametrize('adapter', [HumanevalAdapter, HumanevalplusAdapter])
@pytest.mark.parametrize('opening', ['python\r\n', ' python  \n', '\r\n', 'python\n'])
def test_first_fenced_completion_keeps_indentation(adapter, opening: str) -> None:
    code = '    return 42\n'
    reply = f'Implementation:\n```{opening}{code}```\nExample:\n```python\nprint(f())\n```'

    assert adapter._postprocess(reply) == code


@pytest.mark.parametrize('adapter', [HumanevalAdapter, HumanevalplusAdapter])
def test_raw_completion_is_unchanged(adapter) -> None:
    code = '    return 42\r\n'
    assert adapter._postprocess(code) == code
