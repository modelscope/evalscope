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


@pytest.mark.parametrize('pad_token_id', [0, 1])
def test_batched_checkpoint_excludes_padding_after_stop_string(
    monkeypatch: pytest.MonkeyPatch, pad_token_id: int
) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from transformers.generation import LogitsProcessor

    vocab = {'[PAD]': 0, '[EOS]': 1, 'word': 2, 'stop': 3, 'abcdef': 4, 'short': 5, 'long': 6, '[UNK]': 7}
    backend = Tokenizer(WordLevel(vocab, unk_token='[UNK]'))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        chat_template='{{ messages[0].content }}',
        eos_token='[EOS]',
        pad_token='[EOS]' if pad_token_id == 1 else '[PAD]',
        unk_token='[UNK]',
        padding_side='left',
    )

    class ScriptedTokens(LogitsProcessor):
        def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
            step = input_ids.size(1) - 2
            from_short_prompt = input_ids[:, 0].eq(vocab['short'])
            usual_token = vocab['word'] if step < 2 else vocab['[EOS]']
            target = torch.where(
                from_short_prompt & (step == 0), vocab['stop'], usual_token,
            )
            return torch.full_like(scores, -100.0).scatter_(1, target.unsqueeze(1), 0.0)

    monkeypatch.setattr(modelscope_module, 'batch_queue', Queue())
    monkeypatch.setattr(modelscope_module, 'batch_thread', None)
    api = _make_api()
    api.tokenizer = tokenizer
    api.model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(vocab), n_positions=16, n_embd=8, n_head=1, n_layer=1,
            pad_token_id=pad_token_id, eos_token_id=vocab['[EOS]'], bos_token_id=None,
        )
    ).eval()
    config = GenerateConfig(
        batch_size=2, max_tokens=4, stop_seqs=['stop'], logprobs=True, top_logprobs=1,
        extra_body={'logits_processor': [ScriptedTokens()]},
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        stopped, eos = [
            pool.submit(api.generate, [ChatMessageUser(content=prompt)], [], 'none', config)
            for prompt in ('short word', 'long word')
        ]
        stopped_output, eos_output = stopped.result(timeout=10), eos.result(timeout=10)

    assert stopped_output.usage.output_tokens == 1
    assert [token.token for token in stopped_output.choices[0].logprobs.content] == ['stop']
    assert stopped_output.completion == ''
    assert eos_output.usage.output_tokens == 3
    assert [token.token for token in eos_output.choices[0].logprobs.content] == ['word', 'word', '[EOS]']
    assert [output.stop_reason for output in (stopped_output, eos_output)] == ['stop', 'stop']
