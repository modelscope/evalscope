from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
import torch

from evalscope.api.messages import ChatMessageUser
from evalscope.api.model import GenerateConfig, ModelOutput
from tests.models.test_modelscope_usage import _make_api


class _PromptTokenizer:
    chat_template = None

    def __call__(self, prompts: list[str], **kwargs: Any) -> dict:
        input_ids = torch.tensor([[int(prompt.split()[-1])] for prompt in prompts])
        return {'input_ids': input_ids, 'attention_mask': torch.ones_like(input_ids)}

    def batch_decode(self, sequences: torch.Tensor, **kwargs: Any) -> list[str]:
        return [str(sequence.item()) for sequence in sequences]


@pytest.mark.parametrize('n,expected_choices', [(None, 2), (1, 1)])
def test_batch_keeps_each_prompts_sequences_from_checkpoint_defaults(n: int | None, expected_choices: int) -> None:
    transformers = pytest.importorskip('transformers')
    api = _make_api()
    api.tokenizer = _PromptTokenizer()
    api.model = transformers.GPT2LMHeadModel(
        transformers.GPT2Config(
            vocab_size=8, n_embd=8, n_layer=1, n_head=1, pad_token_id=0, bos_token_id=1, eos_token_id=7
        ),
    ).eval()
    api.model.generation_config.do_sample = True
    api.model.generation_config.num_return_sequences = 2

    def allowed_tokens(batch_id: int, input_ids: torch.Tensor) -> list[int]:
        return [input_ids[-1].item()]

    config = GenerateConfig(batch_size=2, max_tokens=1, n=n, extra_body={'prefix_allowed_tokens_fn': allowed_tokens})

    def generate(text: str) -> ModelOutput:
        return api.generate([ChatMessageUser(content=text)], [], 'none', config)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(generate, ('4', '5')))

    assert [[choice.message.text for choice in output.choices] for output in results] == [
        ['4'] * expected_choices,
        ['5'] * expected_choices,
    ]
