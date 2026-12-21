"""One structured desktop action per turn, using OSWorld's computer_13 representation."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self

from evalscope.api.tool import ToolInfo
from evalscope.api.tool.tool_info import ToolParams
from evalscope.utils.json_schema import JSONSchema

_FIELDS = {
    'MOVE_TO': 'x y',
    'CLICK': 'x y',
    'RIGHT_CLICK': 'x y',
    'DOUBLE_CLICK': 'x y',
    'DRAG_TO': 'x y',
    'MOUSE_DOWN': '',
    'MOUSE_UP': '',
    'SCROLL': 'dy',
    'TYPING': 'text',
    'PRESS': 'key',
    'KEY_DOWN': 'key',
    'KEY_UP': 'key',
    'HOTKEY': 'keys',
    'WAIT': '',
    'DONE': '',
    'FAIL': '',
}

DESKTOP_TOOL = ToolInfo(
    name='desktop',
    description=(
        'Perform one desktop action. Use absolute screenshot pixel coordinates. '
        'DRAG_TO starts at the current pointer. SCROLL dy is positive up, negative down. '
        'Use key names like enter, ctrl, tab, or HOTKEY keys ["ctrl","s"]. '
        'Only provide the parameters listed for the selected action. '
        + ', '.join(f'{name}({fields.replace(" ", ", ")})' for name, fields in _FIELDS.items())
    ),
    parameters=ToolParams(
        properties={
            'action': JSONSchema(type='string', enum=list(_FIELDS)),
            'x': JSONSchema(type='integer'),
            'y': JSONSchema(type='integer'),
            'dy': JSONSchema(type='integer'),
            'text': JSONSchema(type='string'),
            'key': JSONSchema(type='string'),
            'keys': JSONSchema(type='array', items=JSONSchema(type='string')),
        },
        required=['action'],
    ),
)


ASK_USER_TOOL = ToolInfo(
    name='ask_user',
    description='Ask the simulated user for missing information about this task. Use one tool per turn.',
    parameters=ToolParams(properties={'question': JSONSchema(type='string')}, required=['question']),
)


class DesktopAction(BaseModel):
    """Validate untrusted model arguments before dispatch to PyAutoGUI."""

    model_config = ConfigDict(extra='forbid', strict=True)
    action: str
    x: int | None = Field(default=None, ge=0, lt=1920)
    y: int | None = Field(default=None, ge=0, lt=1080)
    dy: int | None = Field(default=None, ge=-100, le=100)
    text: str | None = None
    key: str | None = None
    keys: list[str] | None = Field(default=None, min_length=1, max_length=8)

    @model_validator(mode='after')
    def validate_parameters(self) -> Self:
        """Reject unsupported actions, missing arguments and unsafe key literals."""
        if self.action not in _FIELDS:
            raise ValueError('Unknown desktop action')
        if set(self.parameters()) != set(_FIELDS[self.action].split()):
            raise ValueError(f'{self.action} expects {_FIELDS[self.action] or "no parameters"}')
        # The upstream key handlers interpolate key names into Python string literals.
        for key in self.keys or ([self.key] if self.key is not None else []):
            if not key or not key.isprintable() or "'" in key or '\\' in key:
                raise ValueError('Invalid key name')
        return self

    def parameters(self) -> dict[str, Any]:
        """Return only the arguments for the selected OSWorld action."""
        return self.model_dump(exclude={'action'}, exclude_none=True)
