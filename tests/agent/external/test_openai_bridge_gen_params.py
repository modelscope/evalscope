"""Bridge forwards OpenAI chat-completion generation params to the provider.

Covers the previously-dropped params called out in the bridge server TODO:
``frequency_penalty`` / ``presence_penalty`` / ``logit_bias`` /
``response_format`` (json_schema only).
"""

import asyncio
import json
import urllib.request
from collections.abc import Iterator

import httpx
import pytest

from evalscope.agent.external.bridge import ModelProxyServer
from evalscope.api.model import GenerateConfig, Model
from evalscope.models.openai_compatible import OpenAICompatibleAPI
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner


@pytest.fixture(autouse=True)
def _release_bridge_loop() -> Iterator[None]:
    yield
    AsyncioLoopRunner.shutdown_for_thread()


def _post_json(url: str, body: dict, token: str) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode('utf-8'),
        headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {token}'},
        method='POST',
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode('utf-8'))


def _run(body: dict, endpoint: str = 'chat/completions') -> tuple[dict, dict]:
    requests = []

    def capture(request: httpx.Request) -> httpx.Response:
        assert request.url.path == '/v1/chat/completions'
        requests.append(json.loads(request.content))
        chunk = {
            'id': 'chatcmpl-test',
            'object': 'chat.completion.chunk',
            'created': 0,
            'model': 'mock-openai',
            'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': 'ok'}, 'finish_reason': 'stop'}],
        }
        return httpx.Response(
            200,
            text=f'data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n',
            headers={'content-type': 'text/event-stream'},
        )

    async def _go() -> tuple[dict, dict]:
        proxy = await ModelProxyServer.get_or_start()
        api = OpenAICompatibleAPI('mock-openai', base_url='https://provider.test/v1', api_key='test', max_retries=0)
        async with httpx.AsyncClient(transport=httpx.MockTransport(capture)) as client:
            api._async_client_kwargs['http_client'] = client
            model = Model(api=api, config=GenerateConfig(extra_body={'top_k': 10}))
            try:
                async with proxy.trial_session(model=model, framework='mock') as session:
                    url = f'{proxy.base_url}/openai/v1/{endpoint}'
                    response = await asyncio.to_thread(_post_json, url, body, session.token)
                    upstream, = requests
                    return response, upstream
            finally:
                await api.aclose()
                api.client.close()

    return AsyncioLoopRunner.run(_go())


def test_forwards_developer_instructions_in_message_order() -> None:
    body = {
        'model': 'mock-openai',
        'messages': [
            {'role': 'system', 'content': 'You are an assistant.'},
            {'role': 'developer', 'content': 'Use the tools.'},
            {'role': 'developer', 'content': [{'type': 'text', 'text': 'Cite sources.'}]},
            {'role': 'user', 'content': 'Find the answer.'},
        ],
    }

    _, upstream = _run(body)

    assert [(m['role'], m['content']) for m in upstream['messages']] == [
        ('system', 'You are an assistant.'),
        ('system', 'Use the tools.'),
        ('system', 'Cite sources.'),
        ('user', 'Find the answer.'),
    ]


def test_forwards_penalty_and_logit_bias() -> None:
    body = {
        'model': 'mock-openai',
        'messages': [{'role': 'user', 'content': 'hi'}],
        'frequency_penalty': 0.7,
        'presence_penalty': -0.2,
        'logit_bias': {'42': 10, '43': -10},
        'seed': 1234,
    }
    _, upstream = _run(body)
    assert upstream['frequency_penalty'] == 0.7
    assert upstream['presence_penalty'] == -0.2
    assert upstream['logit_bias'] == {'42': 10, '43': -10}
    assert upstream['seed'] == 1234


def test_forwards_response_format_json_schema_losslessly() -> None:
    schema = {
        'type': 'object',
        'properties': {
            'answer': {
                'type': ['string', 'null'],
                'anyOf': [{'$ref': '#/$defs/Answer'}, {'const': None}],
            }
        },
        '$defs': {'Answer': {'type': 'string', 'pattern': '^ok$'}},
        'required': ['answer'],
    }
    body = {
        'model': 'mock-openai',
        'messages': [{'role': 'user', 'content': 'hi'}],
        'response_format': {
            'type': 'json_schema',
            'json_schema': {'name': 'answer_schema', 'schema': schema, 'strict': True},
        },
    }
    _, upstream = _run(body)
    assert upstream['response_format']['type'] == 'json_schema'
    assert upstream['response_format']['json_schema']['name'] == 'answer_schema'
    assert upstream['response_format']['json_schema']['strict'] is True
    assert upstream['response_format']['json_schema']['schema'] == schema
    assert upstream['top_k'] == 10


@pytest.mark.parametrize(
    ('response_format', 'logit_bias'),
    [
        ({'type': 'text'}, {'not-a-number': 1}),
        ({'type': 'json_object'}, [10]),
        ({'type': 'json_schema', 'json_schema': ['invalid envelope']}, {'42': 'Infinity'}),
        ({'type': 'json_schema', 'json_schema': {'name': 'x', 'schema': {}, 'strict': []}}, None),
    ],
)
def test_ignores_unsupported_formats_and_malformed_options(response_format: dict, logit_bias: object) -> None:
    body = {
        'model': 'mock-openai',
        'messages': [{'role': 'user', 'content': 'hi'}],
        'response_format': response_format,
        'logit_bias': logit_bias,
    }
    response, upstream = _run(body)
    assert response['choices'][0]['message']['content'] == 'ok'
    assert 'response_format' not in upstream
    assert 'logit_bias' not in upstream


def test_responses_forwards_text_format_json_schema() -> None:
    schema = {
        'type': 'object',
        'properties': {'answer': {'type': 'string'}},
        'required': ['answer'],
        'additionalProperties': False,
    }
    body = {
        'model': 'mock-openai',
        'input': 'hi',
        'text': {'format': {'type': 'json_schema', 'name': 'answer_schema', 'schema': schema, 'strict': True}},
    }
    _, upstream = _run(body, endpoint='responses')
    assert upstream['response_format']['type'] == 'json_schema'
    assert upstream['response_format']['json_schema']['name'] == 'answer_schema'
    assert upstream['response_format']['json_schema']['strict'] is True
    assert upstream['response_format']['json_schema']['schema'] == schema


@pytest.mark.parametrize(
    'text',
    [
        {'format': {'type': 'text'}},
        {'format': {'type': 'json_object'}},
        {'format': {'type': 'json_schema', 'name': 'x', 'schema': {}, 'strict': []}},
        {'verbosity': 'low'},
    ],
)
def test_responses_ignores_unsupported_or_malformed_text_format(text: dict) -> None:
    body = {'model': 'mock-openai', 'input': 'hi', 'text': text}
    _, upstream = _run(body, endpoint='responses')
    assert 'response_format' not in upstream
