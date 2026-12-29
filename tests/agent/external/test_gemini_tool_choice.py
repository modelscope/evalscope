"""Preserve function declarations and tool choices through the Gemini bridge."""

from copy import deepcopy

import pytest

from evalscope.agent.external.bridge.translate_gemini import gemini_tool_choice, gemini_tools_to_tool_infos
from evalscope.api.model import GenerateConfig, Model
from evalscope.api.tool import ToolFunction, ToolInfo
from evalscope.models.mockllm import MockLLM
from evalscope.models.utils.openai import openai_chat_tool_choice, openai_chat_tools


def test_gemini_parameter_types_reach_the_model() -> None:
    schema = {
        'type': 'OBJECT',
        'properties': {
            'city': {'type': 'STRING'},
            'hours': {'type': 'ARRAY', 'items': {'type': 'INTEGER'}},
            'output': {
                'type': 'OBJECT',
                'properties': {'type': {'type': 'STRING', 'enum': ['STRING', 'NUMBER']}},
                'default': {'type': 'STRING'},
            },
            'threshold': {'anyOf': [{'type': 'NUMBER'}, {'type': 'NULL'}]},
        },
        'required': ['city', 'hours'],
    }
    original = deepcopy(schema)
    tools = gemini_tools_to_tool_infos([{'functionDeclarations': [{'name': 'forecast', 'parameters': schema}]}])

    params = openai_chat_tools(tools)[0]['function']['parameters']
    assert params['required'] == ['city', 'hours']
    assert params['properties'] == {
        'city': {'type': 'string'},
        'hours': {'type': 'array', 'items': {'type': 'integer'}},
        'output': {
            'type': 'object',
            'properties': {'type': {'type': 'string', 'enum': ['STRING', 'NUMBER']}},
            'default': {'type': 'STRING'},
        },
        'threshold': {'anyOf': [{'type': 'number'}, {'type': 'null'}]},
    }
    assert schema == original


def test_gemini_parameters_json_schema_preserves_nullable_types() -> None:
    schema = {'type': 'object', 'properties': {'city': {'type': ['string', 'null']}}, 'required': ['city']}
    declaration = {'name': 'forecast', 'parametersJsonSchema': schema}
    tools = gemini_tools_to_tool_infos([{'functionDeclarations': [declaration]}])

    params = openai_chat_tools(tools)[0]['function']['parameters']
    assert params['properties'] == schema['properties']
    assert params['required'] == ['city']


@pytest.mark.parametrize('config_key', ['functionCallingConfig', 'function_calling_config'])
def test_any_single_allowed_function(config_key: str) -> None:
    choice = gemini_tool_choice({config_key: {'mode': 'ANY', 'allowedFunctionNames': ['get_weather']}})

    assert choice == ToolFunction(name='get_weather', arguments={})
    assert openai_chat_tool_choice(choice) == {'type': 'function', 'function': {'name': 'get_weather'}}


def test_single_allowed_function_filters_model_tools() -> None:
    choice = gemini_tool_choice({'functionCallingConfig': {'mode': 'ANY', 'allowedFunctionNames': ['get_weather']}})
    tools = [ToolInfo(name=name, description=name) for name in ['get_weather', 'get_time']]
    model = Model(api=MockLLM(model_name='mock-gemini'), config=GenerateConfig())

    _, filtered_tools, model_choice, _ = model._preprocess_input('What is the weather?', tools, choice)

    assert [tool.name for tool in filtered_tools] == ['get_weather']
    assert model_choice == ToolFunction(name='get_weather', arguments={})


@pytest.mark.parametrize(
    ('config', 'expected'),
    [
        (None, None),
        ({}, None),
        ({'functionCallingConfig': {}}, 'auto'),
        ({'functionCallingConfig': {'allowedFunctionNames': ['get_weather']}}, 'auto'),
        ({'functionCallingConfig': {'mode': 'ANY'}}, 'any'),
        ({'functionCallingConfig': {'mode': 'ANY', 'allowedFunctionNames': []}}, 'any'),
        ({'functionCallingConfig': {'mode': 'ANY', 'allowedFunctionNames': ['get_weather', 'get_time']}}, 'any'),
        ({'functionCallingConfig': {'mode': 'AUTO', 'allowedFunctionNames': ['get_weather']}}, 'auto'),
        ({'functionCallingConfig': {'mode': 'NONE', 'allowedFunctionNames': ['get_weather']}}, 'none'),
    ],
)
def test_other_tool_choices_unchanged(config: dict | None, expected: str | None) -> None:
    assert gemini_tool_choice(config) == expected
