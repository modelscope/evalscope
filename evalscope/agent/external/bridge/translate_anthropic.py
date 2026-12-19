"""Anthropic Messages API ⇄ EvalScope native type translation.

P0 scope: text + ``tool_use`` + ``tool_result`` blocks, no extended-thinking
blocks.  Anthropic ``cache_control`` markers are preserved through EvalScope
provider-specific ``internal`` / ``options`` fields.  See
``.qoder/plans/agent_bridge_design.md`` §7.4 for known-lossy cases.
"""

import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

from evalscope.api.messages import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ContentText,
)
from evalscope.api.model import ModelOutput
from evalscope.api.tool import ToolCall, ToolCallError, ToolChoice, ToolFunction, ToolInfo, ToolParams

from ._sse_common import uncached_input_tokens


def unpack_tool_call(tool_call: Any) -> Tuple[str, Dict[str, Any]]:
    """Return ``(name, arguments)`` for a :class:`ToolCall`.

    ``ToolCall.function`` is normally a :class:`ToolFunction` but some
    upstream paths leave it as a bare string; handle both shapes here so
    every emitter / translator can call this instead of re-doing the
    isinstance dance.
    """
    fn = tool_call.function
    if isinstance(fn, ToolFunction):
        return fn.name, fn.arguments or {}
    return str(fn), {}


def anthropic_request_to_messages(body: Dict[str, Any]) -> List[ChatMessage]:
    """Convert an Anthropic Messages request body into a flat ChatMessage list.

    Anthropic stores the system prompt out-of-band on the top-level ``system``
    field; we prepend it as a ``ChatMessageSystem`` so the EvalScope model
    layer sees a single ordered transcript.  ``tool_result`` blocks inside
    user messages become standalone ``ChatMessageTool`` entries to match
    OpenAI's transcript shape.
    """
    messages: List[ChatMessage] = []
    system = body.get('system')
    if isinstance(system, str) and system:
        messages.append(ChatMessageSystem(content=system))
    elif isinstance(system, list):
        content = [_content_text_from_block(b) for b in system if isinstance(b, dict) and b.get('type') == 'text']
        content = [c for c in content if c.text]
        if content:
            messages.append(ChatMessageSystem(content=content))

    for entry in body.get('messages') or []:
        if not isinstance(entry, dict):
            continue
        role = entry.get('role')
        content = entry.get('content')
        if role == 'user':
            messages.extend(_user_blocks_to_messages(content))
        elif role == 'assistant':
            messages.append(_assistant_blocks_to_message(content))
    return messages


def _user_blocks_to_messages(content: Any) -> List[ChatMessage]:
    if isinstance(content, str):
        return [ChatMessageUser(content=content)]
    if not isinstance(content, list):
        return []
    user_content: List[ContentText] = []
    tool_msgs: List[ChatMessage] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get('type')
        if btype == 'text':
            user_content.append(_content_text_from_block(block))
        elif btype == 'tool_result':
            tool_msgs.append(_tool_result_to_message(block))
    # Tool results precede any new user text so the model sees the
    # observation first, then the new prompt (matches OpenAI ordering).
    out: List[ChatMessage] = list(tool_msgs)
    if user_content:
        out.append(ChatMessageUser(content=_content_or_text(user_content)))
    return out


def _tool_result_to_message(block: Dict[str, Any]) -> ChatMessageTool:
    raw = block.get('content', '')
    if isinstance(raw, list):
        text = ''.join(b.get('text', '') for b in raw if isinstance(b, dict) and b.get('type') == 'text')
    else:
        text = str(raw)
    is_error = bool(block.get('is_error', False))
    error = ToolCallError(type='unknown', message=text) if is_error else None
    return ChatMessageTool(
        content=text,
        tool_call_id=block.get('tool_use_id'),
        error=error,
        internal=_anthropic_internal_from_block(block),
    )


def _assistant_blocks_to_message(content: Any) -> ChatMessageAssistant:
    if isinstance(content, str):
        return ChatMessageAssistant(content=content)
    text_content: List[ContentText] = []
    tool_calls: List[ToolCall] = []
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get('type')
            if btype == 'text':
                text_content.append(_content_text_from_block(block))
            elif btype == 'tool_use':
                tool_calls.append(
                    ToolCall(
                        id=block.get('id') or f'toolu_{uuid.uuid4().hex[:12]}',
                        function=ToolFunction(
                            name=block.get('name', ''),
                            arguments=block.get('input') or {},
                        ),
                        internal=_anthropic_internal_from_block(block),
                        type='function',
                    )
                )
    return ChatMessageAssistant(
        content=_content_or_text(text_content),
        tool_calls=tool_calls or None,
    )


def _content_text_from_block(block: Dict[str, Any]) -> ContentText:
    return ContentText(
        text=block.get('text', ''),
        internal=_anthropic_internal_from_block(block),
    )


def _content_or_text(content: List[ContentText]) -> Any:
    if any(_has_anthropic_cache_control(c.internal) for c in content):
        return content
    return '\n'.join(c.text for c in content if c.text)


def _anthropic_internal_from_block(block: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    cache_control = block.get('cache_control')
    if isinstance(cache_control, dict):
        return {'anthropic': {'cache_control': cache_control}}
    return None


def _has_anthropic_cache_control(internal: Any) -> bool:
    return (
        isinstance(internal, dict)
        and isinstance(internal.get('anthropic'), dict)
        and isinstance(internal['anthropic'].get('cache_control'), dict)
    )


def anthropic_tools_to_tool_infos(tools: Sequence[Dict[str, Any]]) -> List[ToolInfo]:
    """Translate Anthropic tool specs to ``ToolInfo``.  Best-effort: any
    unparsable parameter schema falls back to an empty ``ToolParams``."""
    out: List[ToolInfo] = []
    for spec in tools or []:
        if not isinstance(spec, dict):
            continue
        name = spec.get('name')
        if not name:
            continue
        schema = spec.get('input_schema') or {}
        params = ToolParams() if not isinstance(schema, dict) else _safe_tool_params(schema)
        out.append(
            ToolInfo(
                name=name,
                description=spec.get('description', '') or '',
                parameters=params,
                options=_anthropic_internal_from_block(spec),
            )
        )
    return out


def anthropic_tool_choice(raw: Any) -> Optional[ToolChoice]:
    """Map an Anthropic Messages tool choice to the model layer's tool selection."""
    if not isinstance(raw, dict):
        return None
    choice = raw.get('type')
    if choice in ('auto', 'any', 'none'):
        return choice
    if choice == 'tool':
        name = raw.get('name')
        if isinstance(name, str) and name.strip():
            return ToolFunction(name=name, arguments={})
    return None


def _safe_tool_params(schema: Dict[str, Any]) -> ToolParams:
    try:
        # ToolParams.type is Literal['object']; only forward properties/required.
        return ToolParams.model_validate(
            {
                'properties': schema.get('properties', {}) or {},
                'required': schema.get('required', []) or [],
            }
        )
    except Exception:
        return ToolParams()


def model_output_to_anthropic_response(
    output: ModelOutput,
    *,
    request_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Render a :class:`ModelOutput` as an Anthropic Messages response."""
    message = output.message if output.choices else None
    blocks: List[Dict[str, Any]] = []
    if message is not None:
        text = message.text or ''
        if text:
            blocks.append({'type': 'text', 'text': text})
        for tc in message.tool_calls or []:
            name, args = unpack_tool_call(tc)
            blocks.append(
                {
                    'type': 'tool_use',
                    'id': tc.id,
                    'name': name,
                    'input': args,
                }
            )
    if not blocks:
        blocks.append({'type': 'text', 'text': ''})

    stop_reason = anthropic_stop_reason(output)
    usage = anthropic_usage_payload(output.usage)
    return {
        'id': output.id or f'msg_{uuid.uuid4().hex[:24]}',
        'type': 'message',
        'role': 'assistant',
        'content': blocks,
        'model': request_model or output.model or '',
        'stop_reason': stop_reason,
        'stop_sequence': None,
        'usage': usage,
    }


_STOP_REASON_MAP = {
    'stop': 'end_turn',
    'max_tokens': 'max_tokens',
    'tool_calls': 'tool_use',
    'model_length': 'max_tokens',
    'content_filter': 'end_turn',
    'unknown': 'end_turn',
}


def map_stop_reason_to_anthropic(reason: str) -> str:
    """Translate an EvalScope ``StopReason`` to its Anthropic equivalent.

    Public helper (used by :mod:`.sse_anthropic` too) so the mapping
    table lives in exactly one place.
    """
    return _STOP_REASON_MAP.get(reason, 'end_turn')


def anthropic_stop_reason(output: ModelOutput) -> str:
    """Anthropic ``stop_reason`` for ``output``.

    Some OpenAI-compatible backends (Gemini) finish a tool-calling turn with
    ``finish_reason: "stop"``. A ``tool_use`` block with ``end_turn`` makes the
    Anthropic client treat the turn as final and not run the tool, so a message
    that carries tool calls reports ``tool_use`` when the original reason is
    ``stop``. ``content_filter``, ``unknown`` and truncation are left as mapped.
    """
    if not output.choices:
        return map_stop_reason_to_anthropic('stop')
    choice = output.choices[0]
    if choice.stop_reason == 'stop' and choice.message.tool_calls:
        return 'tool_use'
    return map_stop_reason_to_anthropic(choice.stop_reason)


def anthropic_usage_payload(usage: Any) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        'input_tokens': uncached_input_tokens(usage) if usage else 0,
        'output_tokens': usage.output_tokens if usage else 0,
    }
    if usage and usage.input_tokens_cache_write is not None:
        payload['cache_creation_input_tokens'] = usage.input_tokens_cache_write
    if usage and usage.input_tokens_cache_read is not None:
        payload['cache_read_input_tokens'] = usage.input_tokens_cache_read
    return payload
