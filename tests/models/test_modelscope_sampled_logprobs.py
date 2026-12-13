from types import SimpleNamespace
from typing import Any

import pytest
import torch

from evalscope.api.messages import ChatMessageUser
from evalscope.api.model import GenerateConfig
from tests.models.test_modelscope_usage import _make_api


class _Tokenizer:
    chat_template = None

    def __call__(self, prompts: list[str], **kwargs: Any) -> dict:
        return {'input_ids': torch.tensor([[1]]), 'attention_mask': torch.tensor([[1]])}

    def convert_ids_to_tokens(self, token_id: int) -> str:
        return ('zero', 'one', 'two')[token_id]

    def batch_decode(self, sequences: torch.Tensor, **kwargs: Any) -> list[str]:
        return [' '.join(self.convert_ids_to_tokens(token) for token in row.tolist()) for row in sequences]


@pytest.mark.parametrize('enabled,top', [(True, 1), (True, 0), (False, None)])
def test_local_generation_reports_sampled_token_logprobs(enabled: bool, top: int | None) -> None:
    logits = (torch.tensor([[0.0, 4.0, 2.0]]), torch.tensor([[4.0, 1.0, 0.0]]))

    class Model:
        device = 'cpu'

        def generate(self, input_ids: torch.Tensor, output_logits: bool, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(
                sequences=torch.cat((input_ids, torch.tensor([[2, 0]])), dim=1),
                logits=logits if output_logits else None,
            )

    api = _make_api()
    api.tokenizer = _Tokenizer()
    api.model = Model()
    config = GenerateConfig(batch_size=1, do_sample=True, logprobs=enabled, top_logprobs=top)
    output = api.generate([ChatMessageUser(content='prompt')], [], 'none', config)

    choice = output.choices[0]
    assert choice.message.text == 'two zero'
    if not enabled:
        assert choice.logprobs is None
        return

    assert choice.logprobs is not None
    probabilities = choice.logprobs.content
    assert [p.token for p in probabilities] == ['two', 'zero']
    assert [p.bytes for p in probabilities] == [list(b'two'), list(b'zero')]
    expected = [logit.log_softmax(dim=-1)[0, index].item() for logit, index in zip(logits, (2, 0))]
    assert [p.logprob for p in probabilities] == pytest.approx(expected)
    assert [[option.token for option in p.top_logprobs] for p in probabilities] == (
        [['one'], ['zero']] if top else [[], []]
    )
