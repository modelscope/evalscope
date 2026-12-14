from unittest.mock import Mock

import pytest
from openai.types.chat import ChatCompletion

from evalscope.api.model import get_model
from evalscope.api.tool import ToolFunction, ToolInfo
from evalscope.constants import EvalType
from evalscope.utils.argument_utils import get_supported_params


@pytest.mark.parametrize('name', ['lookup', 'unknown'])
def test_explicit_tool_choice_requires_a_matching_tool(monkeypatch, name):
    model = get_model(
        'fixture', EvalType.OPENAI_API, base_url='https://fixture.invalid/v1', api_key='test-key', memoize=False
    )
    model.api._valid_params = get_supported_params(model.api.client.chat.completions.create)
    response = ChatCompletion.model_validate(
        {
            'id': 'fixture',
            'object': 'chat.completion',
            'created': 1,
            'model': 'fixture',
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'ready'}, 'finish_reason': 'stop'}],
        }
    )
    create = Mock(return_value=response)
    monkeypatch.setattr(model.api.client.chat.completions, 'create', create)
    tools = [ToolInfo(name='lookup', description='Lookup a record'), ToolInfo(name='other', description='Other tool')]
    choice = ToolFunction(name=name, arguments={})
    if name == 'lookup':
        model.generate('test', tools=tools, tool_choice=choice)
        assert create.call_args.kwargs['tool_choice']['function']['name'] == 'lookup'
        assert [tool['function']['name'] for tool in create.call_args.kwargs['tools']] == ['lookup']
    else:
        with pytest.raises(ValueError, match=r'explicit tool choice.*unknown'):
            model.generate('test', tools=tools, tool_choice=choice)
        create.assert_not_called()
