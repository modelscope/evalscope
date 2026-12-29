"""Refusal blocks and metadata survive OpenAI Responses API conversion."""

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai.types.responses import Response

from evalscope.api.messages import ChatMessageUser, ContentReasoning, ContentText
from evalscope.api.model import GenerateConfig, ModelOutput
from evalscope.models.openai_responses import OpenAIResponsesAPI
from evalscope.models.utils.openai_responses import response_output_text, response_text_from_dict


def _build_response_payload(case: str) -> dict[str, Any]:
    output: list[dict[str, Any]] = []
    if case == 'reasoning_refusal':
        output.append({
            'type': 'reasoning',
            'id': 'rs_1',
            'summary': [{'type': 'summary_text', 'text': 'Policy check.'}],
        })
    if case in ('pure_refusal', 'reasoning_refusal'):
        parts: list[dict[str, Any]] = [{'type': 'refusal', 'refusal': 'I cannot help with that.'}]
    elif case == 'mixed_text_refusal':
        parts = [
            {'type': 'output_text', 'text': 'Safe overview. ', 'annotations': []},
            {'type': 'refusal', 'refusal': 'Cannot provide exploit details.'},
        ]
    elif case == 'split_refusal':
        parts = [
            {'type': 'refusal', 'refusal': 'I cannot '},
            {'type': 'refusal', 'refusal': 'assist.'},
        ]
    else:
        parts = [
            {'type': 'output_text', 'text': 'caf', 'annotations': []},
            {'type': 'output_text', 'text': 'é', 'annotations': []},
        ]
    output.append({
        'type': 'message',
        'id': 'msg_test',
        'role': 'assistant',
        'status': 'completed',
        'content': parts,
    })
    return {
        'id': 'resp_test',
        'object': 'response',
        'created_at': 1,
        'model': 'fixture',
        'status': 'completed',
        'parallel_tool_calls': True,
        'tool_choice': 'auto',
        'tools': [],
        'output': output,
    }


@pytest.mark.parametrize('asynchronous', [False, True], ids=['sync', 'async'])
@pytest.mark.parametrize('stream', [False, True], ids=['json', 'sse'])
@pytest.mark.parametrize(
    'case',
    ['pure_refusal', 'reasoning_refusal', 'mixed_text_refusal', 'split_refusal', 'plain_split_text'],
)
def test_responses_refusal_blocks(asynchronous: bool, stream: bool, case: str) -> None:
    response_payload = _build_response_payload(case)

    def handle(request: httpx.Request) -> httpx.Response:
        if stream:
            delta_event = {
                'type': 'response.refusal.delta',
                'sequence_number': 0,
                'item_id': 'msg_test',
                'output_index': 0,
                'content_index': 0,
                'delta': 'I',
            }
            completed_event = {'type': 'response.completed', 'sequence_number': 1, 'response': response_payload}
            sse_body = (
                f'event: response.refusal.delta\ndata: {json.dumps(delta_event)}\n\n'
                f'event: response.completed\ndata: {json.dumps(completed_event)}\n\n'
            )
            return httpx.Response(200, text=sse_body, headers={'Content-Type': 'text/event-stream'})
        return httpx.Response(200, json=response_payload)

    config = GenerateConfig(stream=stream, retries=0)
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

    if case == 'pure_refusal':
        assert output.message.content == [ContentText(text='I cannot help with that.', refusal=True)]
        assert output.message.text == 'I cannot help with that.'
    elif case == 'reasoning_refusal':
        assert output.message.content == [
            ContentReasoning(reasoning='Policy check.'),
            ContentText(text='I cannot help with that.', refusal=True),
        ]
        assert output.message.text == 'I cannot help with that.'
    elif case == 'mixed_text_refusal':
        assert output.message.content == [
            ContentText(text='Safe overview. '),
            ContentText(text='Cannot provide exploit details.', refusal=True),
        ]
        assert output.message.text == 'Safe overview. \nCannot provide exploit details.'
    elif case == 'split_refusal':
        assert output.message.content == [ContentText(text='I cannot assist.', refusal=True)]
        assert output.message.text == 'I cannot assist.'
    else:
        assert output.message.content == 'café'
        assert output.message.text == 'café'


def test_response_output_text_and_dict_preserve_refusals() -> None:
    pure = Response.model_validate(_build_response_payload('pure_refusal'))
    mixed = Response.model_validate(_build_response_payload('mixed_text_refusal'))

    assert response_output_text(pure) == 'I cannot help with that.'
    assert response_output_text(mixed) == 'Safe overview. Cannot provide exploit details.'
    assert response_output_text(SimpleNamespace(output=[], output_text='fallback')) == 'fallback'

    assert response_text_from_dict({**pure.model_dump(), 'output_text': ''}) == 'I cannot help with that.'
    assert (
        response_text_from_dict({**mixed.model_dump(), 'output_text': 'Safe overview. '})
        == 'Safe overview. Cannot provide exploit details.'
    )
    assert response_text_from_dict({'output_text': 'fallback', 'output': []}) == 'fallback'
