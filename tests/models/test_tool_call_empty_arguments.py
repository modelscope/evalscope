import pytest

from evalscope.api.tool import ToolInfo, ToolParams, parse_tool_call, validate_tool_arguments
from evalscope.utils.json_schema import JSONSchema

LIST_FILES = ToolInfo(
    name='list_files',
    description='List the files in a directory.',
    parameters=ToolParams(properties={'path': JSONSchema(type='string', description='Directory.')}),
)


@pytest.mark.parametrize('arguments', ['', '   ', '{}'])
def test_call_without_arguments_has_no_arguments(arguments):
    call = parse_tool_call('call_0', 'list_files', arguments, [LIST_FILES])

    assert call.function.arguments == {}
    assert call.parse_error is None
    assert validate_tool_arguments(call, LIST_FILES) is None


def test_bare_value_still_maps_to_the_first_parameter():
    call = parse_tool_call('call_0', 'list_files', 'src', [LIST_FILES])

    assert call.function.arguments == {'path': 'src'}
