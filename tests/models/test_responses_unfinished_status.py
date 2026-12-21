from unittest.mock import AsyncMock, Mock

import pytest
from openai.types.responses import Response

from evalscope.api.model import GenerateConfig, get_model
from evalscope.constants import EvalType


@pytest.mark.parametrize('status', ['queued', 'in_progress', 'cancelled', 'incomplete', 'completed'])
@pytest.mark.parametrize('asynchronous', [False, True], ids=['sync', 'async'])
@pytest.mark.asyncio
async def test_responses_only_scores_finished_results(monkeypatch, status, asynchronous):
    output = (
        [
            {
                'id': 'msg_fixture',
                'type': 'message',
                'role': 'assistant',
                'status': 'completed',
                'content': [{'type': 'output_text', 'text': 'retained answer', 'annotations': []}],
            }
        ]
        if status in {'completed', 'incomplete'}
        else []
    )
    response = Response.model_validate(
        {
            'id': 'resp_fixture',
            'object': 'response',
            'created_at': 1,
            'model': 'fixture',
            'status': status,
            'parallel_tool_calls': True,
            'tool_choice': 'auto',
            'tools': [],
            'output': output,
            'incomplete_details': {'reason': 'max_output_tokens'} if status == 'incomplete' else None,
        }
    )
    model = get_model(
        'fixture',
        EvalType.OPENAI_RESPONSES_API,
        base_url='https://fixture.invalid/v1',
        api_key='test-key',
        config=GenerateConfig(retries=2, retry_interval=0),
        memoize=False,
    )
    dispatch = AsyncMock(return_value=response) if asynchronous else Mock(return_value=response)
    client = model.api.async_client if asynchronous else model.api.client
    monkeypatch.setattr(client.responses, 'create', dispatch)

    async def run():
        if asynchronous:
            return await model.generate_async('test prompt')
        return model.generate('test prompt')

    if status in {'completed', 'incomplete'}:
        result = await run()
        assert result.message.text == 'retained answer'
    else:
        with pytest.raises(ValueError, match=f'status={status}'):
            await run()
    assert dispatch.call_count == 1
