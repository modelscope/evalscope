from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from types import SimpleNamespace
from typing import Any, List

import pytest
import torch

from evalscope.api.messages import ChatMessageUser
from evalscope.api.model import GenerateConfig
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


def test_batched_checkpoint_keeps_prompt_and_completion_metadata_aligned(monkeypatch: pytest.MonkeyPatch) -> None:
    class Tokenizer(_FakeTokenizer):
        def __call__(self, inputs: List[str], **kwargs: Any) -> dict:
            ids = torch.tensor([[0, 0, 7] if 'short prompt' in text else [7, 8, 9] for text in inputs])
            return {'input_ids': ids, 'attention_mask': ids.ne(0).long()}

        def batch_decode(self, sequences: torch.Tensor, **kwargs: Any) -> List[str]:
            return [' '.join(str(token) for token in row if token not in (0, 1)) for row in sequences.tolist()]

        def convert_ids_to_tokens(self, token_id: int) -> str:
            return str(token_id)

    class Checkpoint(_FakeModel):
        generation_config = SimpleNamespace(eos_token_id=1, num_return_sequences=2)

        def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
            assert input_ids.shape == (2, 3)
            assert 'num_return_sequences' not in kwargs
            generated = []
            for padded in input_ids[:, 0].eq(0).tolist():
                generated.extend([[2, 1, 0, 0], [3, 4, 1, 0]] if padded else [[5, 6, 7, 1], [8, 1, 0, 0]])
            completions = torch.tensor(generated)
            logits = torch.zeros((4, 10))
            logits[:, 9] = 4.0
            return SimpleNamespace(
                sequences=torch.cat((input_ids.repeat_interleave(2, dim=0), completions), dim=1),
                logits=(logits,) * completions.size(1),
            )

    monkeypatch.setattr(modelscope_module, 'batch_queue', Queue())
    monkeypatch.setattr(modelscope_module, 'batch_thread', None)
    api = _make_api()
    api.tokenizer = Tokenizer()
    api.model = Checkpoint()
    config = GenerateConfig(batch_size=2, max_tokens=4, logprobs=True, top_logprobs=1)

    with ThreadPoolExecutor(max_workers=2) as pool:
        short, long = [
            pool.submit(api.generate, [ChatMessageUser(content=prompt)], [], 'none', config)
            for prompt in ('short prompt', 'longer prompt')
        ]
        short_output, long_output = short.result(timeout=10), long.result(timeout=10)

    for output, expected in zip(
        (short_output, long_output),
        ((2, 5, ['2', '3 4'], [[2, 1], [3, 4, 1]]), (6, 6, ['5 6 7', '8'], [[5, 6, 7, 1], [8, 1]])),
    ):
        prompt_tokens, output_tokens, texts, ids = expected
        assert output.usage.input_tokens == output.message.perf_metrics.input_tokens == prompt_tokens
        assert output.usage.output_tokens == output.message.perf_metrics.output_tokens == output_tokens
        assert output.usage.total_tokens == prompt_tokens + output_tokens
        assert [choice.message.text for choice in output.choices] == texts
        assert [[int(token.token) for token in choice.logprobs.content] for choice in output.choices] == ids
        for choice in output.choices:
            for token in choice.logprobs.content:
                assert token.top_logprobs[0].token == '9'
                assert token.logprob < token.top_logprobs[0].logprob

    assert [choice.stop_reason for choice in short_output.choices] == ['stop', 'stop']
    assert [choice.stop_reason for choice in long_output.choices] == ['max_tokens', 'stop']
