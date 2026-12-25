# Copyright (c) Alibaba, Inc. and its affiliates.
"""SuperGPQA 5-shot demonstrations: the LaTeX must reach the model as upstream writes it."""

import re

from evalscope.api.dataset import Sample
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig


def _five_shot_prompt() -> str:
    config = TaskConfig(model='test', dataset_args={'super_gpqa': {'few_shot_num': 5}})
    adapter = get_benchmark('super_gpqa', config)
    sample = Sample(input='What is 1 + 1?', choices=['1', '2'], target='B')
    return adapter.format_fewshot_template('', sample)


def test_five_shot_latex_is_intact():
    prompt = _five_shot_prompt()
    assert r'$A = \pi \left(\frac{D}{2}\right)^2$' in prompt
    assert r'\text{Power} = \text{Voltage} \times \text{Current} = 120 \, \text{V}' in prompt


def test_five_shot_prompt_has_no_control_characters():
    assert re.findall(r'[\x00-\x09\x0b-\x1f]', _five_shot_prompt()) == []
