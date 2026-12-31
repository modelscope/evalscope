"""MCP input schemas must describe the same arguments to the model and the executor."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from evalscope.api.agent.mcp.source import _to_tool_info
from evalscope.api.tool import ToolCall, ToolFunction, validate_tool_arguments
from evalscope.models.utils.openai import openai_chat_tool_param


@pytest.mark.parametrize('style', ['$defs', 'definitions', 'inline'])
def test_mcp_preserves_nested_required_fields(style: str) -> None:
    class Place(BaseModel):
        city: str

    class Args(BaseModel):
        place: Place

    schema = Args.model_json_schema()
    if style == 'inline':
        schema['properties']['place'] = schema.pop('$defs')['Place']
    elif style == 'definitions':
        schema['definitions'] = schema.pop('$defs')
        schema['properties']['place'] = {'$ref': '#/definitions/Place'}
    original = deepcopy(schema)
    tool = _to_tool_info(SimpleNamespace(name='lookup', inputSchema=schema))

    assert schema == original
    params = openai_chat_tool_param(tool)['function']['parameters']
    assert params['required'] == ['place']
    place = params['properties']['place']
    assert place['type'] == 'object'
    assert place['required'] == ['city']
    assert place['properties']['city']['type'] == 'string'

    def call(args: dict) -> ToolCall:
        return ToolCall(id='c1', function=ToolFunction(name=tool.name, arguments=args))

    assert validate_tool_arguments(call({'place': {'city': 'Oslo'}}), tool) is None
    assert validate_tool_arguments(call({}), tool) is not None
    assert validate_tool_arguments(call({'place': {}}), tool) is not None
    assert validate_tool_arguments(call({'place': 'Oslo'}), tool) is not None


@pytest.mark.parametrize(('name', 'token'), [('City', 'City'), ('City/Name v1', 'City~1Name%20v1')])
def test_mcp_resolves_reused_refs_without_rewriting_literal_data(name: str, token: str) -> None:
    ref = {'$ref': f'#/$defs/{token}'}
    schema = {
        '$defs': {name: {'type': 'string'}},
        'properties': {
            'origin': {**ref, 'description': 'Starting city'},
            'stops': {'type': 'array', 'items': ref},
            'metadata': {'type': 'object', 'default': ref, 'enum': [ref]},
        },
    }
    tool = _to_tool_info(SimpleNamespace(name='route', inputSchema=schema))
    props = tool.parameters.properties
    assert props['origin'].type == 'string'
    assert props['origin'].description == 'Starting city'
    assert props['stops'].items.type == 'string'
    assert props['metadata'].default == ref
    assert props['metadata'].enum == [ref]


def test_recursive_or_missing_ref_does_not_break_other_mcp_parameters() -> None:
    schema = {
        '$defs': {
            'Node': {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/Node'}}},
            'Name': {'type': 'string'},
        },
        'definitions': {'Name': {'type': 'integer'}},
        'properties': {
            'root': {'$ref': '#/$defs/Node'},
            'missing': {'$ref': '#/$defs/Unknown/Name'},
            'name': {'$ref': '#/$defs/Name'},
            'legacy': {'$ref': '#/definitions/Name'},
        },
    }
    tool = _to_tool_info(SimpleNamespace(name='tree', inputSchema=schema))
    assert tool.parameters.properties['missing'].type is None
    assert tool.parameters.properties['name'].type == 'string'
    assert tool.parameters.properties['legacy'].type == 'integer'
