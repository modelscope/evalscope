"""Agent trace event model.

Replaces the legacy ``TaskState._trajectory`` / ``TrajectoryStep`` mechanism.
The trace is persisted as part of ``ReviewResult.agent_trace`` (no separate
file) and is ``None`` for non-agent benchmarks.
"""

import re
import time
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from evalscope.api.messages import ChatMessage, ChatMessageAssistant, ChatMessageTool
from evalscope.api.model import ModelUsage
from evalscope.api.tool import ToolCall, ToolFunction


class EventType(str, Enum):
    """Canonical event kinds emitted by the AgentLoop or external-agent bridge."""

    MODEL_GENERATE = 'model_generate'
    """A round of ``model.generate`` returned."""

    TOOL_CALL = 'tool_call'
    """Strategy parsed one tool call out of the model output."""

    TOOL_RESULT = 'tool_result'
    """ToolExecutor finished executing a tool call."""

    ENV_EXEC = 'env_exec'
    """Environment executed a raw command (bash, etc.)."""

    ENV_RESET = 'env_reset'
    """A stateful environment returned its initial observation."""

    ERROR = 'error'
    """Parse error / tool error / timeout etc."""

    SUBMIT = 'submit'
    """Strategy declared the task finished (final_answer / submit tool)."""

    NUDGE = 'nudge'
    """System-injected reminder when model fails to call tools."""

    RUN_START = 'run_start'
    """External-agent CLI was launched (framework, cmd/env summary, cwd)."""

    RUN_END = 'run_end'
    """External-agent CLI exited (returncode, timed_out, wall_time)."""


class AgentTraceEvent(BaseModel):
    """Single structured event in an agent trajectory.

    Kept small & JSON-serializable so it can ride along on every
    ``ReviewResult`` without blowing up cache files.
    """

    step: int
    """0-based loop iteration when this event was emitted."""

    timestamp: float = Field(default_factory=time.time)
    """``time.time()`` when recorded (seconds since epoch)."""

    type: EventType
    """Event kind (see :class:`EventType`)."""

    message_id: Optional[str] = None
    """ID of the ``ChatMessage`` this event was emitted for.

    - ``model_generate`` / ``tool_call`` / parse ``error`` / ``submit`` (final_answer)
      → id of the assistant message just produced.
    - ``tool_result`` → id of the tool/user observation message just appended.
    - ``submit`` (post_execution) → id of the last observation message in this step.
    - Loop-level events with no message (e.g. ``max_steps_exceeded``) leave this ``None``.
    """

    latency_ms: Optional[float] = None
    """Wall-clock latency of the operation that produced this event."""

    token_usage: Optional[Dict[str, int]] = None
    """Flat ``input/output/total`` token counts when applicable."""

    payload: Dict[str, Any] = Field(default_factory=dict)
    """Event-specific data (tool name/args, stdout snippet, error message, ...)."""


class AgentTrace(BaseModel):
    """Complete agent trajectory attached to a sample.

    Shared by both the native :class:`AgentLoop` (``framework='native'``) and
    the external-agent bridge (``framework`` set to the runner name, e.g.
    ``'claude-code'`` / ``'mock'``).  ``trial_id`` and ``total_usage`` are
    only populated on the external path.
    """

    framework: Optional[str] = None
    """Where this trace originated: ``'native'`` for AgentLoop runs, the
    registered runner name for external-agent runs."""

    strategy: Optional[str] = None
    """Registered strategy name used for this run (native only)."""

    environment: Optional[str] = None
    """Registered environment name used for this run, if any."""

    max_steps: int = 0
    """Configured ``max_steps`` cap (native only; 0 for external)."""

    trial_id: Optional[str] = None
    """Bridge trial id (external only) for correlating with bridge logs."""

    total_usage: Optional[ModelUsage] = None
    """Aggregate token usage across every ``MODEL_GENERATE`` event."""

    events: List[AgentTraceEvent] = Field(default_factory=list)
    """Ordered event log."""

    def add(self, event: AgentTraceEvent) -> None:
        self.events.append(event)

    def add_event(
        self,
        *,
        step: int,
        type: EventType,
        message_id: Optional[str] = None,
        latency_ms: Optional[float] = None,
        token_usage: Optional[Dict[str, int]] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> AgentTraceEvent:
        """Convenience factory used by the loop implementation."""
        event = AgentTraceEvent(
            step=step,
            type=type,
            message_id=message_id,
            latency_ms=latency_ms,
            token_usage=token_usage,
            payload=payload or {},
        )
        self.events.append(event)
        return event

    @property
    def step_count(self) -> int:
        """Number of distinct ``step`` indices observed in the event log."""
        return len({ev.step for ev in self.events})


__all__ = ['AgentTrace', 'AgentTraceEvent', 'EventType']


def failed_trace(
    framework: str,
    engine: str | None,
    error: str,
    *,
    strategy: str = 'execution',
    partial: tuple[AgentTraceEvent, ...] = (),
) -> AgentTrace:
    """Preserve a failed attempt without recording exception bodies or credentials."""
    trace = AgentTrace(framework=framework, environment=engine, strategy=strategy)
    trace.add_event(step=0, type=EventType.RUN_START, payload={'framework': framework})
    if partial:
        trace.events[0].timestamp = min(event.timestamp for event in partial)
        trace.events.extend(partial)
    last = max(event.step for event in trace.events)
    trace.add_event(step=last + 1, type=EventType.ERROR, payload={'error': error})
    trace.add_event(step=last + 2, type=EventType.RUN_END, payload={'status': 'failed'})
    return trace


_SENSITIVE = re.compile(
    r'(?i)(api[._-]?key|authorization|access[._-]?token|cookie|password|secret|credential|auth_token)'
)
_TOKEN = re.compile(r'(?i)\b(?:bearer\s+[\w.~/+-]+=*|sk-[\w-]{8,}|e2b_[\w-]{8,})')


_ASSIGNMENT = re.compile(
    r"""(?i)\b([\w.-]*(?:api[_-]?key|access[_-]?token|password|secret|auth_token)\s*=\s*)(?:"[^"\n]*"|'[^'\n]*'|[^\s;]+)"""
)


def redact(value: Any, *, secret: str | None = None) -> Any:
    """Strip known credentials from nested attributes before persistence."""
    if isinstance(value, dict):
        if isinstance(value.get('key'), str) and _SENSITIVE.search(value['key']):
            return {'key': value['key'], 'value': {'stringValue': '[REDACTED]'}}
        return {k: '[REDACTED]' if _SENSITIVE.search(k) else redact(v, secret=secret) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v, secret=secret) for v in value]
    if isinstance(value, str):
        if secret:
            value = value.replace(secret, '[REDACTED]')
        return _ASSIGNMENT.sub(r'\1[REDACTED]', _TOKEN.sub('[REDACTED]', value))
    return value


def link_messages(trace: AgentTrace, model: str | None = None) -> list[ChatMessage]:
    """Link observed CLI turns and tool responses to the same messages used by AgentLoop."""
    messages: list[ChatMessage] = []
    turns: dict[int, ChatMessageAssistant] = {}
    calls: dict[str, int] = {}
    for event in trace.events:
        payload = event.payload
        uid = payload.get('tool_call_id') or payload.get('id')
        if not isinstance(uid, str):
            uid = None
        if event.type == EventType.TOOL_RESULT:
            if uid in calls:
                event.step = calls[uid]
            text = payload.get('output', payload.get('stdout'))
            if isinstance(text, str):
                msg = ChatMessageTool(content=text, tool_call_id=uid, function=payload.get('name'))
                event.message_id = msg.id
                messages.append(msg)
            continue
        if event.type not in (EventType.MODEL_GENERATE, EventType.TOOL_CALL):
            continue
        if (
            event.type == EventType.MODEL_GENERATE
            and not payload.get('text')
            and not event.token_usage
            and not payload.get('model')
        ):
            continue
        turn = turns.get(event.step)
        if turn is None:
            turn = ChatMessageAssistant(content='', model=payload.get('model') or model)
            turns[event.step] = turn
            messages.append(turn)
        event.message_id = turn.id
        if event.type == EventType.MODEL_GENERATE and payload.get('text'):
            turn.content = payload['text']
        if event.type == EventType.TOOL_CALL and uid:
            calls[uid] = event.step
            args = {'command': payload['command']} if 'command' in payload else payload.get('arguments', {})
            if not isinstance(args, dict):
                args = {'input': args}
            tool = ToolCall(id=uid, function=ToolFunction(name=payload.get('name') or 'tool', arguments=args))
            if turn.tool_calls is None:
                turn.tool_calls = []
            turn.tool_calls.append(tool)
    return messages
