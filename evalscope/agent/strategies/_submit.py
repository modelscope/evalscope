"""Shared parsing and extraction for schema-validated ``submit`` tool calls."""

from typing import List, Optional

from evalscope.agent.tools.submit import SUBMIT_TOOL_INFO
from evalscope.api.agent import AgentContext, ParsedAction
from evalscope.api.messages import ChatMessage
from evalscope.api.tool import ToolCall, validate_tool_arguments


def extract_submit_answer(submit_call: ToolCall) -> Optional[str]:
    """Return an explicitly supplied submit answer as prediction text."""
    arguments = submit_call.function.arguments
    if 'answer' not in arguments or arguments['answer'] is None or arguments['answer'] == '':
        return None
    return str(arguments['answer'])


def extract_final_submit_answer(
    messages: List[ChatMessage],
    *,
    enabled: bool = True,
) -> Optional[str]:
    """Return the answer from the most recent accepted ``submit`` tool call.

    An accepted ``submit`` call is intercepted in ``parse_output`` and ends the
    loop before tool dispatch, so no ``ChatMessageTool`` observation is
    appended for it. Calls that were dispatched to :class:`ToolExecutor`
    (for example, rejected by schema validation or run when ``submit``
    interception is disabled) produce a trailing ``ChatMessageTool`` in the
    same turn and must not override a later fallback answer.
    """
    if not enabled:
        return None

    dispatched_call_ids: set[str] = set()
    for msg in reversed(messages):
        if msg.role == 'tool':
            tool_call_id = getattr(msg, 'tool_call_id', None)
            if isinstance(tool_call_id, str):
                dispatched_call_ids.add(tool_call_id)
            continue
        if msg.role == 'assistant':
            if msg.tool_calls:
                submit_call = next((tc for tc in msg.tool_calls if tc.function.name == 'submit'), None)
                if (
                    submit_call is not None
                    and not submit_call.parse_error
                    and submit_call.id not in dispatched_call_ids
                ):
                    return extract_submit_answer(submit_call)
            dispatched_call_ids.clear()
    return None


def parse_submit_action(
    tool_calls: List[ToolCall],
    raw_text: str,
    ctx: AgentContext,
    *,
    enabled: bool = True,
) -> Optional[ParsedAction]:
    """Return the terminal action for a submit call, or ``None`` if absent.

    A submit whose arguments failed to parse, and an invalid submit when schema
    validation is enabled, remain executable actions, allowing
    :class:`ToolExecutor` to return the standard parsing observation instead of
    ending the episode with an answer the model never finished writing. When a
    submit call is rejected, every call of the turn is kept so each one gets an
    observation.
    """
    if not enabled:
        return None

    submit_call = next((call for call in tool_calls if call.function.name == 'submit'), None)
    if submit_call is None:
        return None

    if submit_call.parse_error:
        return ParsedAction(tool_calls=list(tool_calls), raw_text=raw_text)
    if ctx.validate_tool_arguments and validate_tool_arguments(submit_call, SUBMIT_TOOL_INFO) is not None:
        return ParsedAction(tool_calls=list(tool_calls), raw_text=raw_text)
    answer = extract_submit_answer(submit_call)
    return ParsedAction(final_answer=answer if answer is not None else '', raw_text=raw_text)
