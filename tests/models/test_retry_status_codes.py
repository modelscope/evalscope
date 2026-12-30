"""``generation_config.retry_status_codes`` retries selected HTTP status codes.

Gateways may report a transient backend failure with a status code the OpenAI SDK
classifies as non-retryable (HTTP 400 -> BadRequestError). ``retry_status_codes`` is an
opt-in list of status codes that re-arms such errors as retryable, while errors that can
be degraded (context length / content filter) must keep flowing to ``handle_bad_request``.
"""
import asyncio
from types import SimpleNamespace
from typing import Optional

import httpx
import openai
import pytest
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from evalscope.api.model import GenerateConfig
from evalscope.models.openai_compatible import OpenAICompatibleAPI
from evalscope.models.utils.openai import openai_completion_params


def _completion() -> ChatCompletion:
    return ChatCompletion.model_validate({
        'id': 'completion-id',
        'created': 1,
        'model': 'test-model',
        'object': 'chat.completion',
        'choices': [{
            'index': 0,
            'finish_reason': 'stop',
            'message': {'role': 'assistant', 'content': 'ok'},
        }],
        'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
    })


def _chunk(content: str, *, finish_reason: str = 'stop') -> ChatCompletionChunk:
    return ChatCompletionChunk.model_validate({
        'id': 'completion-id',
        'created': 1,
        'model': 'test-model',
        'object': 'chat.completion.chunk',
        'choices': [{
            'index': 0,
            'finish_reason': finish_reason,
            'delta': {'content': content},
        }],
    })


def _bad_request(message: str = 'unknown error', *, headers: Optional[dict] = None) -> openai.BadRequestError:
    request = httpx.Request('POST', 'https://example.test/v1/chat/completions')
    body = {
        'error': {'message': message, 'type': 'Internal Server Error'},
        'request_id': 'body-rid',
        'type': 'error',
    }
    response = httpx.Response(400, request=request, headers=headers or {}, json=body)
    return openai.BadRequestError(f'Error code: 400 - {message}', response=response, body=body)


def _prepare_api(monkeypatch: pytest.MonkeyPatch) -> OpenAICompatibleAPI:
    api = object.__new__(OpenAICompatibleAPI)
    api.base_url = 'https://example.test/v1'
    api.model_name = 'test-model'
    api.resolve_tools = lambda tools, tool_choice, config: (tools, tool_choice, config)
    api.completion_params = lambda config, tools: {'model': 'test-model'}  # non-streaming
    api.validate_request_params = lambda request: None
    api.on_response = lambda response: None
    api.chat_choices_from_completion = lambda completion, tools: []

    monkeypatch.setattr('evalscope.models.openai_compatible.openai_chat_messages', lambda *args, **kwargs: [])
    monkeypatch.setattr(
        'evalscope.models.openai_compatible.model_output_from_openai',
        lambda completion, choices: SimpleNamespace(
            content=completion.choices[0].message.content,
            usage=None,
            message=SimpleNamespace(),
            time=None,
        ),
    )
    return api


def _install_client(
    monkeypatch: pytest.MonkeyPatch, api: OpenAICompatibleAPI, create, async_mode: bool
) -> None:
    if async_mode:

        async def create_async(**request):
            return create(**request)

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_async)))
        monkeypatch.setattr(OpenAICompatibleAPI, 'async_client', property(lambda self: client))
    else:
        api.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def _generate(api: OpenAICompatibleAPI, config: GenerateConfig, async_mode: bool):
    if async_mode:
        return asyncio.run(api.generate_async([], [], None, config))
    return api.generate([], [], None, config)


@pytest.mark.parametrize('async_mode', [False, True], ids=['sync', 'async'])
def test_retry_status_codes_retries_gateway_400(monkeypatch: pytest.MonkeyPatch, async_mode: bool) -> None:
    api = _prepare_api(monkeypatch)
    attempts = 0

    def create(**request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise _bad_request()
        return _completion()

    _install_client(monkeypatch, api, create, async_mode)
    result = _generate(api, GenerateConfig(retries=3, retry_interval=0, retry_status_codes=[400]), async_mode)

    assert attempts == 2
    assert result.content == 'ok'


@pytest.mark.parametrize('async_mode', [False, True], ids=['sync', 'async'])
def test_bad_request_without_opt_in_is_not_retried(monkeypatch: pytest.MonkeyPatch, async_mode: bool) -> None:
    api = _prepare_api(monkeypatch)
    attempts = 0

    def create(**request):
        nonlocal attempts
        attempts += 1
        raise _bad_request()

    _install_client(monkeypatch, api, create, async_mode)

    with pytest.raises(openai.BadRequestError):
        _generate(api, GenerateConfig(retries=3, retry_interval=0), async_mode)

    assert attempts == 1


def test_retry_status_codes_ignores_unlisted_status(monkeypatch: pytest.MonkeyPatch) -> None:
    api = _prepare_api(monkeypatch)
    attempts = 0

    def create(**request):
        nonlocal attempts
        attempts += 1
        raise _bad_request()

    api.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    with pytest.raises(openai.BadRequestError):
        api.generate([], [], None, GenerateConfig(retries=3, retry_interval=0, retry_status_codes=[429, 503]))

    assert attempts == 1


def test_retry_status_codes_does_not_hijack_a_degradable_bad_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """A context-length 400 must still degrade to model_length instead of burning the retry ladder."""
    api = _prepare_api(monkeypatch)
    attempts = 0

    def create(**request):
        nonlocal attempts
        attempts += 1
        raise _bad_request('maximum context length is 4096 tokens')

    api.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result = api.generate([], [], None, GenerateConfig(retries=3, retry_interval=0, retry_status_codes=[400]))

    assert attempts == 1
    assert result.stop_reason == 'model_length'


@pytest.mark.parametrize('async_mode', [False, True], ids=['sync', 'async'])
def test_retry_status_codes_retries_400_raised_while_consuming_a_stream(
    monkeypatch: pytest.MonkeyPatch, async_mode: bool
) -> None:
    """Some SDK/stream paths surface the HTTP status only when chunks start arriving."""
    api = _prepare_api(monkeypatch)
    api.completion_params = lambda config, tools: {'model': 'test-model', 'stream': True}
    attempts = 0

    def create(**request):
        nonlocal attempts
        attempts += 1
        attempt = attempts
        if async_mode:

            async def stream_async():
                if attempt == 1:
                    raise _bad_request()
                yield _chunk('ok')

            return stream_async()

        def stream():
            if attempt == 1:
                raise _bad_request()
            yield _chunk('ok')

        return stream()

    _install_client(monkeypatch, api, create, async_mode)
    result = _generate(api, GenerateConfig(retries=3, retry_interval=0, retry_status_codes=[400]), async_mode)

    assert attempts == 2
    assert result.content == 'ok'


@pytest.mark.parametrize('async_mode', [False, True], ids=['sync', 'async'])
def test_retry_status_codes_keeps_error_details_when_retries_are_exhausted(
    monkeypatch: pytest.MonkeyPatch, async_mode: bool
) -> None:
    api = _prepare_api(monkeypatch)
    attempts = 0
    error = _bad_request(headers={'x-request-id': 'header-rid'})

    def create(**request):
        nonlocal attempts
        attempts += 1
        raise error

    _install_client(monkeypatch, api, create, async_mode)

    with pytest.raises(openai.APIConnectionError) as caught:
        _generate(api, GenerateConfig(retries=2, retry_interval=0, retry_status_codes=[400]), async_mode)

    assert attempts == 2
    assert caught.value.status_code == 400
    assert caught.value.body == error.body
    assert caught.value.request_id == 'header-rid'
    assert caught.value.response is error.response
    assert caught.value.__cause__ is error


def test_retry_status_codes_is_not_forwarded_to_completion_params() -> None:
    params = openai_completion_params(
        model='test-model', config=GenerateConfig(retry_status_codes=[400]), tools=False
    )

    assert 'retry_status_codes' not in params
