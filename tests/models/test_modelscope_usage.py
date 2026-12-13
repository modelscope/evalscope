from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, List

import pytest
import torch

from evalscope.api.messages import ChatMessageUser
from evalscope.api.model import GenerateConfig, ModelOutput
from evalscope.models import modelscope as modelscope_module
from evalscope.models.modelscope import GenerateOutput, ModelScopeAPI


class _FakeTokenizer:

    chat_template = None

    def __call__(self, *args: Any, **kwargs: Any) -> dict:
        raise AssertionError('tokenizer must not be called when batched_generate is mocked')

    def batch_decode(self, *args: Any, **kwargs: Any) -> list:
        raise AssertionError('batch_decode must not be called when batched_generate is mocked')


class _FakeModel:

    device = 'cpu'

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError('model.generate must not be called when batched_generate is mocked')


def _make_api() -> ModelScopeAPI:
    """Build a ModelScopeAPI without loading any weights."""
    api = object.__new__(ModelScopeAPI)
    api.model_name = 'test-model'
    api.tokenizer = _FakeTokenizer()
    api.model = _FakeModel()
    api.chat_template = None
    api.tokenizer_call_args = {}
    api.enable_thinking = None
    return api


def test_generate_aggregates_usage_across_choices(monkeypatch: Any) -> None:
    responses: List[GenerateOutput] = [
        GenerateOutput(
            output='first',
            input_tokens=10,
            output_tokens=4,
            total_tokens=14,
            logprobs=None,
            time=1.2,
            stop_reason='stop',
        ),
        GenerateOutput(
            output='second',
            input_tokens=10,
            output_tokens=6,
            total_tokens=16,
            logprobs=None,
            time=1.5,
            stop_reason='max_tokens',
        ),
    ]
    monkeypatch.setattr(modelscope_module, 'batched_generate', lambda _input: responses)

    output = _make_api().generate(
        input=[ChatMessageUser(content='hi')],
        tools=[],
        tool_choice='none',
        config=GenerateConfig(),
    )

    assert [choice.message.text for choice in output.choices] == ['first', 'second']
    # usage must aggregate over all returned choices, not just the last one
    assert output.usage.input_tokens == 20
    assert output.usage.output_tokens == 10
    assert output.usage.total_tokens == 30
    assert output.time == pytest.approx(1.5)
    assert output.message.perf_metrics.input_tokens == 20
    assert output.message.perf_metrics.output_tokens == 10


def test_batched_prompt_usage_excludes_left_padding() -> None:
    class PaddedTokenizer(_FakeTokenizer):
        def __call__(self, inputs: list[str], **kwargs: Any) -> dict:
            lengths = [len(prompt.split()) for prompt in inputs]
            width = max(lengths)
            attention_mask = torch.tensor([[0] * (width - length) + [1] * length for length in lengths])
            return {'input_ids': attention_mask.clone(), 'attention_mask': attention_mask}

        def batch_decode(self, sequences: torch.Tensor, **kwargs: Any) -> list[str]:
            return [' '.join(map(str, sequence.tolist())) for sequence in sequences]

    class LocalModel(_FakeModel):
        def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
            assert input_ids.shape == (2, 5)
            completions = torch.tensor([[2, 3], [2, 3]])
            return SimpleNamespace(sequences=torch.cat((input_ids, completions), dim=1), logits=None)

    api = _make_api()
    api.tokenizer = PaddedTokenizer()
    api.model = LocalModel()
    config = GenerateConfig(batch_size=2, extra_body={'max_length': 7})

    def generate(text: str) -> ModelOutput:
        return api.generate([ChatMessageUser(content=text)], [], 'none', config)

    with ThreadPoolExecutor(max_workers=2) as executor:
        outputs = list(executor.map(generate, ('short', 'a longer test message')))

    assert [output.completion for output in outputs] == ['2 3', '2 3']
    assert [output.stop_reason for output in outputs] == ['max_tokens', 'max_tokens']
    assert [output.usage.input_tokens for output in outputs] == [2, 5]
    assert [output.usage.output_tokens for output in outputs] == [2, 2]
    assert [output.usage.total_tokens for output in outputs] == [4, 7]
    assert [output.perf_metrics.input_tokens for output in outputs] == [2, 5]
