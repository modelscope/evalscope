"""Bridge forwards OpenAI chat-completion generation params to GenerateConfig.

Covers the previously-dropped params called out in the bridge server TODO:
``frequency_penalty`` / ``presence_penalty`` / ``logit_bias`` /
``response_format`` (json_schema only).
"""

import asyncio
import json
import urllib.error
import urllib.request

import pytest

from evalscope.agent.external.bridge import ModelProxyServer
from evalscope.api.messages import ChatMessageUser
from evalscope.api.model import GenerateConfig, Model, ModelOutput
from evalscope.api.model.model_output import ChatCompletionChoice
from evalscope.models.mockllm import MockLLM
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner


@pytest.fixture(autouse=True)
def _release_bridge_loop():
    yield
    AsyncioLoopRunner.shutdown_for_thread()


class _ConfigCapture(MockLLM):
    """MockLLM that records the GenerateConfig it was called with."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.captured_config = None

    def generate(self, input, tools, tool_choice, config):  # noqa: A002
        self.captured_config = config
        return super().generate(input, tools, tool_choice, config)


def _build_model() -> Model:
    from evalscope.api.messages import ChatMessageAssistant

    out = ModelOutput(
        model='mock-openai',
        choices=[ChatCompletionChoice(message=ChatMessageAssistant(content='ok'), stop_reason='stop')],
    )
    return Model(api=_ConfigCapture(model_name='mock-openai', custom_outputs=[out]), config=GenerateConfig())


def _post_json(url: str, body: dict, token: str) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode('utf-8'),
        headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {token}'},
        method='POST',
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode('utf-8'))


def _run(body: dict):
    async def _go():
        proxy = await ModelProxyServer.get_or_start()
        model = _build_model()
        async with proxy.trial_session(model=model, framework='mock') as session:
            url = f'{proxy.base_url}/openai/v1/chat/completions'

            def _request():
                return _post_json(url, body, session.token), model.api.captured_config

            return await asyncio.get_running_loop().run_in_executor(None, _request)

    return AsyncioLoopRunner.run(_go())


def test_forwards_penalty_and_logit_bias():
    body = {
        'model': 'mock-openai',
        'messages': [{'role': 'user', 'content': 'hi'}],
        'frequency_penalty': 0.7,
        'presence_penalty': -0.2,
        'logit_bias': {'42': 10, '43': -10},
        'seed': 1234,
    }
    _, config = _run(body)
    assert config.frequency_penalty == 0.7
    assert config.presence_penalty == -0.2
    assert config.logit_bias == {42: 10.0, 43: -10.0}
    assert config.seed == 1234


def test_forwards_response_format_json_schema():
    schema = {'type': 'object', 'properties': {'answer': {'type': 'string'}}, 'required': ['answer']}
    body = {
        'model': 'mock-openai',
        'messages': [{'role': 'user', 'content': 'hi'}],
        'response_format': {
            'type': 'json_schema',
            'json_schema': {'name': 'answer_schema', 'schema': schema, 'strict': True},
        },
    }
    _, config = _run(body)
    assert config.response_schema is not None
    assert config.response_schema.name == 'answer_schema'
    assert config.response_schema.json_schema.type == 'object'
    assert config.response_schema.strict is True


def test_ignores_text_response_format_and_malformed_bias():
    body = {
        'model': 'mock-openai',
        'messages': [{'role': 'user', 'content': 'hi'}],
        'response_format': {'type': 'text'},
        'logit_bias': {'not-a-number': 1},
    }
    _, config = _run(body)
    assert config.response_schema is None
    assert config.logit_bias is None
