import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock

import pytest

from evalscope.agent.external.bridge import ModelProxyServer
from evalscope.api.agent.trace import EventType
from evalscope.api.model import GenerateConfig, ModelOutput

from .test_bridge_lifecycle import _fake_session


@pytest.mark.parametrize(
    'handler_name,error_type',
    [
        ('_respond_json', 'anthropic'),
        ('_respond_json_openai', 'openai'),
        ('_respond_json_responses', 'openai'),
        ('_respond_json_gemini', 'gemini'),
    ],
)
@pytest.mark.parametrize('with_choices', [False, True])
@pytest.mark.parametrize('retry_stop_reason', ['stop', 'model_length', 'content_filter'])
def test_json_output_error_keeps_failed_turn_out_of_trace(
    handler_name: str, error_type: str, with_choices: bool, retry_stop_reason: str
) -> None:
    async def run() -> None:
        failed = (
            ModelOutput.from_content('test-model', 'discard this answer', error='upstream rejected the response')
            if with_choices
            else ModelOutput(model='test-model', error='upstream rejected the response')
        )
        succeeded = ModelOutput.from_content('test-model', 'retry', stop_reason=retry_stop_reason)
        model = AsyncMock()
        model.generate_async.side_effect = [failed, succeeded]
        proxy = ModelProxyServer('127.0.0.1', None, asyncio.get_running_loop())
        session = _fake_session(model)
        handler = getattr(proxy, handler_name)
        config: dict[str, Any] = {'gen_config': GenerateConfig()}
        if handler_name != '_respond_json':
            config['tool_choice'] = None

        response = await handler(session, {'model': 'test-model'}, [], [], **config)
        assert response.status == 502
        payload = json.loads(response.text)
        assert 'upstream rejected the response' in payload['error']['message']
        if error_type == 'gemini':
            assert payload['error']['code'] == 502
            assert payload['error']['status'] == 'UNAVAILABLE'
        else:
            assert payload['error']['type'] == 'api_error'
        if error_type == 'anthropic':
            assert payload['type'] == 'error'

        trace = session.recorder.snapshot()
        assert session.recorder.current_step == -1
        assert session.recorder.messages() == []
        assert [(event.type, event.step) for event in trace.events] == [(EventType.ERROR, 0)]

        response = await handler(session, {'model': 'test-model'}, [], [], **config)
        assert response.status == 200
        trace = session.recorder.snapshot()
        assert session.recorder.current_step == 0
        assert len(session.recorder.messages()) == 1
        assert [(event.type, event.step) for event in trace.events] == [
            (EventType.ERROR, 0),
            (EventType.MODEL_GENERATE, 0),
        ]

    asyncio.run(run())
