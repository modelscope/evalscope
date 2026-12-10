"""Shared parsing for schema-validated ``submit`` tool calls."""

from typing import List, Optional

from evalscope.agent.tools.submit import SUBMIT_TOOL_INFO
from evalscope.api.agent import AgentContext, ParsedAction
from evalscope.api.tool import ToolCall, validate_tool_arguments


def extract_submit_answer(submit_call: ToolCall) -> Optional[str]:
    """Return an explicitly supplied submit answer as prediction text."""
    arguments = submit_call.function.arguments
    if 'answer' not in arguments or arguments['answer'] is None or arguments['answer'] == '':
        return None
    return str(arguments['answer'])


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
    ending the episode with an answer the model never finished writing. For an
    unparsable submit every call of the turn is kept, so each one gets an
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
        return ParsedAction(tool_calls=[submit_call], raw_text=raw_text)
    answer = extract_submit_answer(submit_call)
    return ParsedAction(final_answer=answer if answer is not None else '', raw_text=raw_text)
