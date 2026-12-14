from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('modelscope')

from evalscope.api.model import GenerateConfig, get_model
from evalscope.constants import EvalType


def test_modelscope_excludes_padding_from_completed_sequences(monkeypatch):
    class Tokenizer:
        pad_token = '<eos>'
        chat_template = None

        def __call__(self, inputs, **kwargs):
            return {'input_ids': torch.tensor([[7, 8]]), 'attention_mask': torch.tensor([[1, 1]])}

        def batch_decode(self, sequences, **kwargs):
            return [' '.join(str(int(token)) for token in row if int(token) not in (1, 2)) for row in sequences]

    class Checkpoint:
        device = 'cpu'
        generation_config = SimpleNamespace(eos_token_id=[1, 2])

        def generate(self, **kwargs):
            assert kwargs['num_return_sequences'] == 2
            return SimpleNamespace(
                sequences=torch.tensor([[7, 8, 3, 2, 1, 1], [7, 8, 4, 5, 6, 1]]),
                logits=None,
            )

    monkeypatch.setattr('evalscope.models.modelscope.AutoModelForCausalLM.from_pretrained', lambda *a, **k: Checkpoint())
    monkeypatch.setattr('evalscope.models.modelscope.AutoTokenizer.from_pretrained', lambda *a, **k: Tokenizer())
    model = get_model('fixture', EvalType.CHECKPOINT, memoize=False)
    result = model.generate('test', config=GenerateConfig(n=2, do_sample=True, max_tokens=4, batch_size=1))

    assert [choice.message.text for choice in result.choices] == ['3', '4 5 6']
    assert result.usage.output_tokens == 6
    assert result.message.perf_metrics.output_tokens == 6
    assert result.choices[0].stop_reason == 'stop'
