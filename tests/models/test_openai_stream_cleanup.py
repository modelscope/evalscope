from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from openai import AsyncStream, Stream

from evalscope.api.model import GenerateConfig, get_model
from evalscope.constants import EvalType


@pytest.mark.parametrize('eval_type', [EvalType.OPENAI_API, EvalType.OPENAI_RESPONSES_API])
@pytest.mark.parametrize('asynchronous', [False, True])
@pytest.mark.asyncio
async def test_failed_openai_stream_closes_before_retry(monkeypatch, eval_type, asynchronous):

    def interrupted():
        yield SimpleNamespace(choices=[], usage=None, type='response.created')
        raise RuntimeError('fixture interrupted the stream')

    async def interrupted_async():
        for chunk in interrupted():
            yield chunk

    streams = []
    for _ in range(2):
        stream = object.__new__(AsyncStream if asynchronous else Stream)
        stream._iterator = interrupted_async() if asynchronous else interrupted()
        stream.response = SimpleNamespace(close=Mock(), aclose=AsyncMock())
        streams.append(stream)

    model = get_model(
        'fixture',
        eval_type,
        base_url='https://fixture.invalid/v1',
        api_key='test-key',
        config=GenerateConfig(stream=True, retries=2, retry_interval=0),
        memoize=False,
    )
    client = model.api.async_client if asynchronous else model.api.client
    resource = client.responses if eval_type == EvalType.OPENAI_RESPONSES_API else client.chat.completions
    attempt = 0

    def create(**kwargs):
        nonlocal attempt
        if attempt:
            if asynchronous:
                streams[0].response.aclose.assert_awaited_once()
            else:
                streams[0].response.close.assert_called_once()
        stream = streams[attempt]
        attempt += 1
        return stream

    dispatch = AsyncMock(side_effect=create) if asynchronous else Mock(side_effect=create)
    monkeypatch.setattr(resource, 'create', dispatch)

    with pytest.raises(RuntimeError, match='fixture interrupted'):
        if asynchronous:
            await model.generate_async('test')
        else:
            model.generate('test')

    assert dispatch.call_count == 2
    for stream in streams:
        if asynchronous:
            stream.response.aclose.assert_awaited_once()
        else:
            stream.response.close.assert_called_once()
