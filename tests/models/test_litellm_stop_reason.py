from unittest.mock import AsyncMock, Mock

import pytest
from openai.types.chat import ChatCompletion

litellm = pytest.importorskip('litellm')

from evalscope.api.messages import ChatMessageUser
from evalscope.api.model import GenerateConfig
from evalscope.models import litellm_compatible
from evalscope.models.litellm_compatible import LiteLLMAPI


@pytest.mark.asyncio
@pytest.mark.parametrize('async_generation', [False, True], ids=['sync', 'async'])
async def test_litellm_sample_stop_reasons(monkeypatch: pytest.MonkeyPatch, async_generation: bool) -> None:
    model = 'openai/test-model'
    errors = [
        litellm.ContextWindowExceededError('Request is too large', model=model, llm_provider='openai'),
        litellm.ContentPolicyViolationError('Request was blocked', model=model, llm_provider='openai'),
    ]
    success = ChatCompletion.model_validate({
        'id': 'completion-id',
        'created': 1,
        'model': model,
        'object': 'chat.completion',
        'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'answer'}}],
    })
    bad_request = litellm.BadRequestError('Invalid parameter', model=model, llm_provider='openai')
    results = [*errors, success, bad_request]
    api = LiteLLMAPI(model_name=model)
    warning_mock = Mock()
    monkeypatch.setattr(litellm_compatible.logger, 'warning', warning_mock)
    if async_generation:
        completion = AsyncMock(side_effect=results)
        monkeypatch.setattr(litellm, 'acompletion', completion)
    else:
        completion = Mock(side_effect=results)
        monkeypatch.setattr(litellm, 'completion', completion)

    request = {
        'input': [ChatMessageUser(content='question')],
        'tools': [],
        'tool_choice': 'none',
        'config': GenerateConfig(retries=2, retry_interval=0),
    }

    expected = [
        ('model_length', errors[0].message),
        ('content_filter', errors[1].message),
        ('stop', 'answer'),
    ]
    for stop_reason, content in expected:
        output = await api.generate_async(**request) if async_generation else api.generate(**request)
        assert output.stop_reason == stop_reason
        assert output.error is None
        assert output.message.content == content

    assert warning_mock.call_count == 2

    with pytest.raises(litellm.BadRequestError) as excinfo:
        if async_generation:
            await api.generate_async(**request)
        else:
            api.generate(**request)
    assert excinfo.value is bad_request
    assert completion.call_count == 4
