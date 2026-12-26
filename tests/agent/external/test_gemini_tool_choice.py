"""Preserve forced function selection through the Gemini bridge."""

import pytest

from evalscope.agent.external.bridge.translate_gemini import gemini_tool_choice, gemini_tools_to_tool_infos
from evalscope.api.model import GenerateConfig, Model
from evalscope.api.tool import ToolFunction, ToolInfo
from evalscope.models.mockllm import MockLLM
from evalscope.models.utils.openai import openai_chat_tool_choice


@pytest.mark.parametrize('config_key', ['functionCallingConfig', 'function_calling_config'])
@pytest.mark.parametrize('names_key', ['allowedFunctionNames', 'allowed_function_names'])
def test_any_single_allowed_function(config_key: str, names_key: str) -> None:
    choice = gemini_tool_choice({config_key: {'mode': 'ANY', names_key: ['get_weather']}})

    assert choice == ToolFunction(name='get_weather', arguments={})
    assert openai_chat_tool_choice(choice) == {'type': 'function', 'function': {'name': 'get_weather'}}


@pytest.mark.parametrize('declarations_key', ['functionDeclarations', 'function_declarations'])
@pytest.mark.parametrize('schema_key', ['parametersJsonSchema', 'parameters_json_schema'])
def test_function_declaration_preserves_json_schema(declarations_key: str, schema_key: str) -> None:
    schema = {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}
    declaration = {'name': 'get_weather', schema_key: schema}

    (tool,) = gemini_tools_to_tool_infos([{declarations_key: [declaration]}])

    assert tool.name == 'get_weather'
    assert tool.parameters.required == ['city']
    assert tool.parameters.properties['city'].type == 'string'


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
