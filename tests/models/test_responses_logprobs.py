"""Token log probabilities survive the Responses API model conversion."""

import asyncio
import json
from typing import Any

import httpx
import pytest

from evalscope.api.messages import ChatMessageUser
from evalscope.api.model import GenerateConfig, ModelOutput
from evalscope.models.openai_responses import OpenAIResponsesAPI

TOKENS = [
    {'token': 'caf', 'logprob': -0.5, 'bytes': [99, 97, 102], 'top_logprobs': []},
    {'token': 'é', 'logprob': -0.2, 'bytes': [195, 169], 'top_logprobs': []},
]
LOGPROBS_INCLUDE = 'message.output_text.logprobs'


@pytest.mark.parametrize('asynchronous', [False, True], ids=['sync', 'async'])
@pytest.mark.parametrize('stream', [False, True], ids=['json', 'sse'])
@pytest.mark.parametrize('mode', ['unset', 'logprobs', 'top-zero', 'top-two'])
def test_responses_logprobs(asynchronous: bool, stream: bool, mode: str) -> None:
    requests: list[dict[str, Any]] = []
    top_logprobs = {'top-zero': 0, 'top-two': 2}.get(mode)
    tokens = TOKENS
    if mode == 'top-two':
        tokens = [
            {**token, 'top_logprobs': [{'token': 'e', 'logprob': -3.0, 'bytes': [101]}]} for token in TOKENS
        ]

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        parts = []
        for token in tokens:
            part = {'type': 'output_text', 'text': token['token'], 'annotations': []}
            if LOGPROBS_INCLUDE in body.get('include', []):
                part['logprobs'] = [token]
            parts.append(part)
        response = {
            'id': 'resp_test',
            'object': 'response',
            'created_at': 1,
            'model': 'fixture',
            'status': 'completed',
            'parallel_tool_calls': True,
            'tool_choice': 'auto',
            'tools': [],
            'output': [
                {'type': 'message', 'id': 'msg_test', 'role': 'assistant', 'status': 'completed', 'content': parts}
            ],
        }
        if stream:
            event = {'type': 'response.completed', 'sequence_number': 0, 'response': response}
            return httpx.Response(
                200,
                text=f'event: response.completed\ndata: {json.dumps(event)}\n\n',
                headers={'Content-Type': 'text/event-stream'},
            )
        return httpx.Response(200, json=response)

    extra_body = {'include': ['reasoning.encrypted_content']} if top_logprobs is not None else None
    config = GenerateConfig(
        stream=stream,
        logprobs=True if mode == 'logprobs' else None,
        top_logprobs=top_logprobs,
        extra_body=extra_body,
        retries=0,
    )
    transport = httpx.MockTransport(handle)
    with httpx.Client(transport=transport) as http_client:
        api = OpenAIResponsesAPI(
            model_name='fixture', base_url='https://provider.invalid/v1', api_key='test', http_client=http_client
        )
        messages = [ChatMessageUser(content='answer')]

        async def generate() -> ModelOutput:
            async with httpx.AsyncClient(transport=transport) as async_http_client:
                api._async_client_kwargs['http_client'] = async_http_client
                try:
                    return await api.generate_async(messages, [], 'none', config)
                finally:
                    await api.aclose()

        output = asyncio.run(generate()) if asynchronous else api.generate(messages, [], 'none', config)

    assert len(requests) == 1
    assert requests[0].get('top_logprobs') == top_logprobs
    assert output.message.text == 'café'
    logprobs = output.choices[0].logprobs
    if mode == 'unset':
        assert 'include' not in requests[0]
        assert logprobs is None
    else:
        expected_include = ['reasoning.encrypted_content'] if top_logprobs is not None else []
        assert requests[0]['include'] == [*expected_include, LOGPROBS_INCLUDE]
        assert logprobs is not None
        assert logprobs.model_dump() == {'content': tokens}
        assert config.extra_body == ({'include': expected_include} if expected_include else None)
