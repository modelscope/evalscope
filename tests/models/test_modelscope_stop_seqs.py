from typing import Any, List, Optional

import pytest

from evalscope.api.messages import ChatMessageUser
from evalscope.api.model import GenerateConfig
from evalscope.models import modelscope as modelscope_module
from evalscope.models.modelscope import GenerateOutput
from tests.models.test_modelscope_usage import _make_api


def _completion(monkeypatch: Any, output: str, stop_seqs: Optional[List[str]]) -> str:
    """Return the completion ``ModelScopeAPI.generate`` reports when the model decodes to ``output``."""

    def fake_batched_generate(generate_input: Any) -> List[GenerateOutput]:
        return [
            GenerateOutput(
                output=output,
                input_tokens=1,
                output_tokens=1,
                total_tokens=2,
                logprobs=None,
                time=0.0,
                stop_reason='stop',
            )
        ]

    monkeypatch.setattr(modelscope_module, 'batched_generate', fake_batched_generate)
    # StopStringCriteria reads the tokenizer vocabulary; generation itself is stubbed out above.
    monkeypatch.setattr('transformers.generation.StopStringCriteria', lambda tokenizer, stop_strings: None)
    result = _make_api().generate(
        input=[ChatMessageUser(content='hi')],
        tools=[],
        tool_choice='none',
        config=GenerateConfig(stop_seqs=stop_seqs),
    )
    return result.completion


@pytest.mark.parametrize(
    ('output', 'stop_seqs', 'completion'),
    [
        # Generation stops on the token that completes the stop sequence, which stays in the decoded text.
        ('The answer is 42.\n\nQuestion:', ['\n\nQuestion:'], 'The answer is 42.'),
        # The completing token can run past the stop sequence.
        ('Answer: B ####', ['###'], 'Answer: B '),
        # The earliest stop sequence wins, whatever its position in the list.
        ('A\nQuestion: next\n\n', ['\n\n', 'Question:'], 'A\n'),
        ('Question: first', ['Question:'], ''),
    ],
)
def test_stop_sequence_is_not_returned(monkeypatch: Any, output: str, stop_seqs: List[str], completion: str) -> None:
    assert _completion(monkeypatch, output, stop_seqs) == completion


@pytest.mark.parametrize('stop_seqs', [None, ['STOP']])
def test_output_without_a_stop_sequence_is_unchanged(monkeypatch: Any, stop_seqs: Optional[List[str]]) -> None:
    assert _completion(monkeypatch, 'The answer is 42.', stop_seqs) == 'The answer is 42.'


@pytest.mark.parametrize('stop_seqs', [[], [''], ['', 'STOP']])
def test_checkpoint_ignores_empty_stop_strings(monkeypatch: Any, stop_seqs: List[str]) -> None:
    def stop_string_criteria(tokenizer, stop_strings):
        assert stop_strings == ['STOP']
        return object()

    def fake_batched_generate(generate_input):
        if 'STOP' in stop_seqs:
            assert len(generate_input.generator.keywords['stopping_criteria']) == 1
        else:
            assert 'stopping_criteria' not in generate_input.generator.keywords
        return [GenerateOutput('answer STOP after', 1, 4, 5, None, 0.0, 'stop')]

    monkeypatch.setattr('transformers.generation.StopStringCriteria', stop_string_criteria)
    monkeypatch.setattr(modelscope_module, 'batched_generate', fake_batched_generate)
    result = _make_api().generate(
        input=[ChatMessageUser(content='hi')], tools=[], tool_choice='none', config=GenerateConfig(stop_seqs=stop_seqs)
    )

    assert result.completion == ('answer ' if 'STOP' in stop_seqs else 'answer STOP after')
