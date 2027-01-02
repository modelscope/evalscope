import copy

import pytest
from pydantic import ValidationError

from evalscope.api.messages.perf_metrics import PerformanceMetrics
from evalscope.api.model.model_output import ChatCompletionChoice, ModelOutput


@pytest.mark.parametrize('invalid_input', [None, 123, 'invalid', []])
def test_chat_completion_choice_non_dict_raises_validation_error(invalid_input) -> None:
    with pytest.raises(ValidationError):
        ChatCompletionChoice.model_validate(invalid_input)


def test_chat_completion_choice_migrates_stop_reason_without_mutating_input() -> None:
    payload = {'message': {'content': 'hello'}, 'stop_reason': 'length'}
    snapshot = copy.deepcopy(payload)

    choice = ChatCompletionChoice.model_validate(payload)

    assert choice.stop_reason == 'max_tokens'
    assert payload == snapshot


def test_model_output_absorbs_legacy_perf_metrics_without_mutating_input() -> None:
    legacy_perf = {'latency': 1.25, 'ttft': 0.15}
    payload = {
        'model': 'test-model',
        'perf_metrics': legacy_perf,
        'choices': [{'message': {'content': 'hello'}, 'stop_reason': 'stop'}],
    }
    snapshot = copy.deepcopy(payload)

    output = ModelOutput.model_validate(payload)

    assert output.perf_metrics == PerformanceMetrics(latency=1.25, ttft=0.15)
    assert output.choices[0].message.perf_metrics == PerformanceMetrics(latency=1.25, ttft=0.15)
    assert payload == snapshot


def test_model_output_legacy_perf_metrics_preserves_existing_message_metrics_without_mutating() -> None:
    payload = {
        'model': 'test-model',
        'perf_metrics': {'latency': 9.9},
        'choices': [{'message': {'content': 'hello', 'perf_metrics': {'latency': 0.5}}}],
    }
    snapshot = copy.deepcopy(payload)

    output = ModelOutput.model_validate(payload)

    assert output.perf_metrics == PerformanceMetrics(latency=0.5)
    assert payload == snapshot


def test_model_output_legacy_null_perf_metrics_does_not_mutate_input() -> None:
    payload = {
        'model': 'test-model',
        'perf_metrics': None,
        'choices': [{'message': {'content': 'hello'}}],
    }
    snapshot = copy.deepcopy(payload)

    output = ModelOutput.model_validate(payload)

    assert output.perf_metrics is None
    assert payload == snapshot


def test_model_output_empty_choices_properties() -> None:
    output = ModelOutput(model='test-model', choices=[])

    assert output.empty is True
    assert output.perf_metrics is None
    assert output.completion == ''
    assert output.stop_reason == 'unknown'
    with pytest.raises(ValueError, match='no completion choices'):
        _ = output.message


def test_model_output_with_choices_properties() -> None:
    output = ModelOutput.from_content(model='test-model', content='hello', stop_reason='stop')

    assert output.empty is False
    assert output.stop_reason == 'stop'
    assert output.message.text == 'hello'
    assert output.completion == 'hello'
