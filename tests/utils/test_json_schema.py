from copy import deepcopy
from dataclasses import InitVar, dataclass, field
from typing import ClassVar, Dict, Literal, Tuple, TypedDict
from unittest import mock

import pytest
from pydantic import BaseModel, ValidationError

from evalscope.api.tool import ToolCall, ToolFunction, validate_tool_arguments
from evalscope.api.tool.tool_info import ToolParams, parse_tool_info
from evalscope.models.utils.openai import openai_chat_tool_param
from evalscope.utils.json_schema import JSONSchema, json_schema


def test_fixed_tuple_tool_arguments() -> None:
    def tool(pair: tuple[int, str]) -> str:
        """Accept an integer and a label."""
        return pair[1]

    info = parse_tool_info(tool)
    parameters = openai_chat_tool_param(info)['function']['parameters']
    assert parameters['properties']['pair'] == {
        'type': 'array',
        'prefixItems': [{'type': 'integer'}, {'type': 'string'}],
        'minItems': 2,
        'maxItems': 2,
    }

    def call(pair: list) -> ToolCall:
        return ToolCall(id='call', function=ToolFunction(name=info.name, arguments={'pair': pair}))

    assert validate_tool_arguments(call([1, 'a']), info) is None
    for invalid in ([1, 2], ['a', 'b'], [1], [1, 'a', 2]):
        assert validate_tool_arguments(call(invalid), info) is not None, invalid


def test_pydantic_schema_preserves_nested_tuple_constraints() -> None:
    class Payload(BaseModel):
        pairs: list[tuple[int, str]]

    schema = json_schema(Payload).properties['pairs'].items

    assert schema == json_schema(Tuple[int, str])
    assert schema.minItems == schema.maxItems == 2


@pytest.mark.parametrize('annotation', [tuple[()], Tuple[()]])
def test_empty_tuple_schema(annotation: type) -> None:
    assert json_schema(annotation).model_dump(exclude_none=True) == {'type': 'array', 'maxItems': 0}


def test_single_element_tuple_schema() -> None:
    assert json_schema(tuple[str]).model_dump(exclude_none=True) == {
        'type': 'array',
        'prefixItems': [{'type': 'string'}],
        'minItems': 1,
        'maxItems': 1,
    }


def test_unparameterized_typing_tuple_schema() -> None:
    assert json_schema(Tuple).model_dump(exclude_none=True) == {'type': 'array', 'items': {}}


@pytest.mark.parametrize('annotation', [tuple[int, ...], Tuple[int, ...], list[int], set[int]])
def test_homogeneous_array_schema(annotation: type) -> None:
    assert json_schema(annotation).model_dump(exclude_none=True) == {'type': 'array', 'items': {'type': 'integer'}}


@dataclass
class DataclassPayload:
    count: 'int'
    tags: 'list[str]' = field(default_factory=list)
    enabled: bool = True


def test_tool_schema_resolves_dataclass_string_annotations() -> None:
    def tool(payload: DataclassPayload) -> str:
        """Accept a dataclass payload."""
        return str(payload.count)

    schema = parse_tool_info(tool).parameters.properties['payload']

    assert schema.properties['count'].type == 'integer'
    assert schema.properties['tags'].type == 'array'
    assert schema.properties['tags'].items.type == 'string'
    assert schema.properties['enabled'].type == 'boolean'
    assert schema.required == ['count']


def test_dataclass_schema_preserves_unresolved_annotation_behavior() -> None:
    class LocalValue:
        pass

    @dataclass
    class UnresolvedPayload:
        count: int
        value: 'LocalValue'

    schema = json_schema(UnresolvedPayload)

    assert schema.properties['count'].type == 'integer'
    assert schema.properties['value'].type is None
    assert schema.required == ['count', 'value']


def test_dataclass_schema_excludes_pseudo_fields() -> None:
    @dataclass
    class WithPseudoFields:
        count: int
        tmp: InitVar[int]
        version: ClassVar[int] = 3

    schema = json_schema(WithPseudoFields)

    assert set(schema.properties) == {'count'}
    assert schema.properties['count'].type == 'integer'
    assert schema.required == ['count']


def test_typed_dict_schema_degrades_on_unresolvable_annotation() -> None:
    class LocalValue:
        pass

    class UnresolvedDict(TypedDict):
        count: int
        value: 'LocalValue'

    with mock.patch('evalscope.utils.json_schema.logger') as mock_logger:
        schema = json_schema(UnresolvedDict)

    mock_logger.warning.assert_called_once()
    assert schema.properties['count'].type == 'integer'
    assert schema.properties['value'].type is None
    assert schema.required == ['count', 'value']


def test_parse_tool_info_degrades_on_unresolvable_annotation() -> None:
    def tool(count: int, payload: 'NotDefinedAnywhere') -> str:  # noqa: F821
        """Accept a payload.

        Args:
            count: how many
            payload: the payload
        """
        return str(count)

    info = parse_tool_info(tool)

    assert set(info.parameters.properties) == {'count', 'payload'}
    assert info.parameters.properties['count'].type is None
    assert info.parameters.properties['payload'].type is None
    assert info.parameters.properties['count'].description == 'how many'
    assert info.parameters.required == ['count', 'payload']


@pytest.mark.parametrize('keyword', ['default', 'enum'])
def test_schema_conversion_preserves_literal_values(keyword: str) -> None:
    literal = {'type': 'str', 'nested': [{'type': 'int'}]}
    value = [literal] if keyword == 'enum' else literal
    raw = {'type': 'dict', keyword: value}
    original = deepcopy(raw)

    schema = JSONSchema.model_validate(raw)

    assert schema.type == 'object'
    assert getattr(schema, keyword) == value
    assert raw == original


@pytest.mark.parametrize(
    'nested',
    [
        {'properties': {'payload': {'type': 'dict', 'default': {'type': 'str'}}}},
        {'items': {'type': 'dict', 'default': {'type': 'str'}}},
        {'additionalProperties': {'type': 'dict', 'default': {'type': 'str'}}},
        {'anyOf': [{'type': 'dict', 'default': {'type': 'str'}}]},
    ],
)
def test_schema_conversion_still_normalizes_nested_schema_types(nested: dict) -> None:
    schema = JSONSchema.model_validate(nested).model_dump(exclude_none=True)
    child = next(iter(schema.values()))
    if 'properties' in schema:
        child = child['payload']
    elif 'anyOf' in schema:
        child = child[0]

    assert child['type'] == 'object'
    assert child['default'] == {'type': 'str'}


class Payload(BaseModel):
    options: Dict[str, str] = {'type': 'str'}


def test_tool_schema_preserves_pydantic_field_defaults() -> None:
    def tool(payload: Payload) -> str:
        """Accept a payload."""
        return payload.options['type']

    info = parse_tool_info(tool)

    assert info.parameters.properties['payload'].properties['options'].default == {'type': 'str'}


@pytest.mark.parametrize('value', ['read', 0, False, None, {'type': 'str'}, ['read']])
def test_schema_preserves_single_value_constraints(value: object) -> None:
    raw = {'const': value}
    original = deepcopy(raw)

    schema = JSONSchema.model_validate(raw).model_dump(exclude_none=True)

    assert schema['enum'] == [value]
    assert raw == original


@pytest.mark.parametrize(
    'nested',
    [
        {'properties': {'mode': {'const': 'read'}}},
        {'items': {'const': 'read'}},
        {'additionalProperties': {'const': 'read'}},
        {'anyOf': [{'const': 'read'}, {'type': 'null'}]},
    ],
)
def test_nested_schema_preserves_single_value_constraints(nested: dict) -> None:
    schema = JSONSchema.model_validate(nested).model_dump(exclude_none=True)
    child = next(iter(schema.values()))
    if 'properties' in schema:
        child = child['mode']
    elif 'anyOf' in schema:
        child = child[0]

    assert child == {'enum': ['read']}


class LiteralPayload(BaseModel):
    mode: Literal['read']
    count: Literal[0]
    enabled: Literal[False]
    empty: Literal[None]
    modes: list[Literal['read']]


class NestedLiteralPayload(BaseModel):
    payload: LiteralPayload


@pytest.mark.parametrize(
    'field, invalid',
    [('mode', 'write'), ('count', 1), ('enabled', True), ('empty', 'value'), ('modes', ['write'])],
)
def test_tool_schema_preserves_pydantic_literal_constraints(field: str, invalid: object) -> None:
    def tool(value: NestedLiteralPayload) -> str:
        """Accept a payload with single-value fields."""
        return value.payload.mode

    info = parse_tool_info(tool)
    valid = {'mode': 'read', 'count': 0, 'enabled': False, 'empty': None, 'modes': ['read']}
    arguments = {'value': {'payload': valid}}
    call = ToolCall(id='call', function=ToolFunction(name=info.name, arguments=arguments))

    assert validate_tool_arguments(call, info) is None

    invalid_arguments = deepcopy(arguments)
    invalid_arguments['value']['payload'][field] = invalid
    invalid_call = ToolCall(id='call', function=ToolFunction(name=info.name, arguments=invalid_arguments))
    assert validate_tool_arguments(invalid_call, info) is not None

    parameters = openai_chat_tool_param(info)['function']['parameters']
    properties = parameters['properties']['value']['properties']['payload']['properties']
    for name in ['mode', 'count', 'enabled', 'empty']:
        assert properties[name]['enum'] == [valid[name]]
    assert properties['modes']['items']['enum'] == ['read']


NULLABLE_TOOL_SCHEMA = {
    'type': 'object',
    'properties': {
        'location': {'type': 'string'},
        'units': {'type': ['string', 'null'], 'enum': ['celsius', 'fahrenheit', None]},
    },
    'required': ['location', 'units'],
    'additionalProperties': False,
}


def test_schema_accepts_a_list_of_types() -> None:
    schema = JSONSchema.model_validate({'type': ['array', 'null'], 'items': {'type': 'str'}})

    assert schema.type == ['array', 'null']
    assert schema.items.type == 'string'
    assert schema.model_dump(exclude_none=True) == {'type': ['array', 'null'], 'items': {'type': 'string'}}


def _bridge_tool_params(api: str):
    from evalscope.agent.external.bridge.translate_anthropic import anthropic_tools_to_tool_infos
    from evalscope.agent.external.bridge.translate_gemini import gemini_tools_to_tool_infos
    from evalscope.agent.external.bridge.translate_openai import openai_tools_to_tool_infos
    from evalscope.agent.external.bridge.translate_responses import responses_tools_to_tool_infos

    schema = deepcopy(NULLABLE_TOOL_SCHEMA)
    if api == 'chat':
        infos = openai_tools_to_tool_infos([
            {'type': 'function', 'function': {'name': 'get_weather', 'parameters': schema, 'strict': True}}
        ])
    elif api == 'responses':
        infos = responses_tools_to_tool_infos([
            {'type': 'function', 'name': 'get_weather', 'parameters': schema, 'strict': True}
        ])
    elif api == 'anthropic':
        infos = anthropic_tools_to_tool_infos([{'name': 'get_weather', 'input_schema': schema}])
    else:
        infos = gemini_tools_to_tool_infos([
            {'functionDeclarations': [{'name': 'get_weather', 'parametersJsonSchema': schema}]}
        ])
    return infos[0]


@pytest.mark.parametrize('api', ['chat', 'responses', 'anthropic', 'gemini'])
def test_bridge_keeps_tool_schema_with_nullable_property(api: str) -> None:
    tool = _bridge_tool_params(api)

    assert list(tool.parameters.properties) == ['location', 'units']
    assert tool.parameters.required == ['location', 'units']
    assert tool.parameters.model_dump(exclude_none=True)['properties']['units']['type'] == ['string', 'null']

    def call(arguments: dict) -> ToolCall:
        return ToolCall(id='call_1', function=ToolFunction(name='get_weather', arguments=arguments))

    assert validate_tool_arguments(call({'location': 'Paris', 'units': None}), tool) is None
    assert validate_tool_arguments(call({'location': 'Paris', 'units': 'celsius'}), tool) is None
    assert validate_tool_arguments(call({'location': 'Paris', 'units': 5}), tool) is not None


def test_schema_accepts_a_single_entry_type_list() -> None:
    assert JSONSchema.model_validate({'type': ['str']}).type == ['string']


@pytest.mark.parametrize('bad_type', [[], ['string', 'string'], ['str', 'string'], ['null', 'string', 'None']])
def test_schema_rejects_empty_or_duplicate_type_list(bad_type: list) -> None:
    with pytest.raises(ValidationError):
        JSONSchema.model_validate({'type': bad_type})
    with pytest.raises(ValidationError):
        ToolParams.model_validate({'properties': {'opt': {'type': bad_type}}})


@pytest.mark.parametrize('bad_type', [[], ['string', 'string'], ['str', 'string']])
def test_chat_bridge_does_not_skip_validation_for_malformed_type_list(bad_type: list) -> None:
    from evalscope.agent.external.bridge.translate_openai import openai_tools_to_tool_infos

    schema = {
        'type': 'object',
        'properties': {'z': {'type': 'integer'}, 'opt': {'type': bad_type}},
        'required': ['z'],
    }
    tool = openai_tools_to_tool_infos([{'type': 'function', 'function': {'name': 'f', 'parameters': schema}}])[0]
    call = ToolCall(id='call_1', function=ToolFunction(name='f', arguments={'opt': 4}))

    assert validate_tool_arguments(call, tool) is not None
