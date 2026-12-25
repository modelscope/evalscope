"""Project native CLI event streams without storing credentials or reasoning."""

import json
from collections.abc import Iterator
from typing import Any

from evalscope.api.agent.trace import AgentTraceEvent, EventType


def _rows(output: str) -> Iterator[dict]:
    for line in output.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            yield row


def _usage(raw: dict, step: int, *, aggregate: bool = False) -> AgentTraceEvent:
    counts = {name: raw[name + '_tokens'] for name in ('input', 'output') if type(raw.get(name + '_tokens')) is int}
    return AgentTraceEvent(
        step=step,
        type=EventType.ENV_EXEC if aggregate else EventType.MODEL_GENERATE,
        token_usage=counts,
        payload={'source': 'turn_usage' if aggregate else 'native'},
    )


_MAX_TEXT = 65536


def _text(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = [v.get('text') for v in value if isinstance(v, dict) and v.get('type') in ('text', 'output_text')]
        return '\n'.join(v for v in parts if isinstance(v, str)) if parts else None
    return None


def _file_arguments(args: Any) -> dict[str, str]:
    # Only retain file paths, never file contents, patches, or arbitrary tool arguments.
    if not isinstance(args, dict):
        return {}
    return {k: args[k][:4096] for k in ('path', 'file_path', 'filePath') if isinstance(args.get(k), str)}


def _tool(
    step: int,
    name: str,
    uid: str,
    *,
    result: bool = False,
    error: Any = None,
    command: str | None = None,
    output: Any = None,
    stdout: Any = None,
    stderr: Any = None,
    exit_code: Any = None,
    latency_ms: Any = None,
    truncated: bool = False,
    arguments: Any = None,
) -> AgentTraceEvent:
    payload = {'name': name, 'id': uid, 'tool_call_id': uid}
    if not result and not command and (paths := _file_arguments(arguments)):
        payload['arguments'] = paths
    if result:
        payload['error'] = error if type(error) is bool else 'unknown'
        if type(exit_code) is int:
            payload['exit_code'] = exit_code
    for key, value in [('command', command), ('output', output), ('stdout', stdout), ('stderr', stderr)]:
        text = _text(value)
        if text is not None:
            payload[key] = text[:_MAX_TEXT]
            truncated |= len(text) > _MAX_TEXT
    if truncated:
        payload['truncated'] = True
    return AgentTraceEvent(
        step=step,
        type=EventType.TOOL_RESULT if result else EventType.TOOL_CALL,
        latency_ms=latency_ms if type(latency_ms) in (float, int) and latency_ms >= 0 else None,
        payload=payload,
    )


def codex_events(output: str) -> list[AgentTraceEvent]:
    """Keep paired native item events and per-turn usage, without counting turns as model requests."""
    events = []
    for row in _rows(output):
        kind = row.get('type')
        if kind == 'turn.completed' and isinstance(row.get('usage'), dict):
            events.append(_usage(row['usage'], len(events) + 1, aggregate=True))
        item = row.get('item')
        if kind not in ('item.started', 'item.completed') or not isinstance(item, dict):
            continue
        action = item.get('type')
        if action == 'agent_message' and kind == 'item.completed' and isinstance(item.get('text'), str):
            events.append(
                AgentTraceEvent(
                    step=len(events) + 1,
                    type=EventType.MODEL_GENERATE,
                    payload={'text': item['text'], 'source': 'cli_message'},
                )
            )
            continue
        if action not in ('command_execution', 'mcp_tool_call', 'file_change'):
            continue
        error = {'completed': False, 'failed': True}.get(item.get('status'))
        if type(item.get('exit_code')) is int:
            error = item['exit_code'] != 0
        completed = kind == 'item.completed'
        response = item.get('aggregated_output')
        if action == 'mcp_tool_call' and isinstance(item.get('result'), dict):
            response = item['result'].get('content')
        events.append(
            _tool(
                len(events) + 1,
                action,
                item.get('id'),
                result=completed,
                error=error,
                command=None if completed else item.get('command'),
                output=response if completed and item.get('stdout') is None else None,
                stdout=item.get('stdout') if completed else None,
                stderr=item.get('stderr') if completed else None,
                exit_code=item.get('exit_code') if completed else None,
                latency_ms=item.get('duration_ms') if completed else None,
            )
        )
    return events


def claude_result(output: str, *, partial: bool = False) -> tuple[str, list[AgentTraceEvent]]:
    """Read stream-json tool pairs, deduplicating assistant blocks by message ID."""
    events = []
    names = {}
    turns = {}
    seen_calls = set()
    result = None
    for row in _rows(output):
        if row.get('type') == 'result':
            result = row
            continue
        message = row.get('message')
        if not isinstance(message, dict) or row.get('type') not in ('user', 'assistant'):
            continue
        if row['type'] == 'assistant':
            uid = message.get('id')
            turn = turns.get(uid)
            if turn is None:
                turn = AgentTraceEvent(
                    step=len(events) + 1,
                    type=EventType.MODEL_GENERATE,
                    payload={'model': message.get('model'), 'message_id': uid},
                )
                events.append(turn)
                if uid:
                    turns[uid] = turn
            text = _text(message.get('content'))
            if text and text != turn.payload.get('text'):
                turn.payload['text'] = '\n'.join(filter(None, [turn.payload.get('text'), text]))
        for block in message.get('content') or []:
            if not isinstance(block, dict):
                continue
            if row['type'] == 'assistant' and block.get('type') == 'tool_use':
                uid = block.get('id')
                if uid and uid in seen_calls:
                    continue
                seen_calls.add(uid)
                names[uid] = block.get('name') or 'tool'
                args = block.get('input') or {}
                events.append(
                    _tool(
                        turn.step,
                        names[uid],
                        uid,
                        command=args.get('command') if isinstance(args, dict) else None,
                        arguments=args,
                    )
                )
            if block.get('type') == 'tool_result':
                uid = block.get('tool_use_id')
                events.append(
                    _tool(
                        len(events) + 1,
                        names.get(uid, 'tool'),
                        uid,
                        result=True,
                        error=block.get('is_error'),
                        output=block.get('content'),
                    )
                )
    if partial:
        return '', events
    if not result or result.get('is_error') or not isinstance(result.get('result'), str):
        error = RuntimeError('Claude Code did not return a successful final result.')
        error.trace_events = tuple(events)
        raise error
    if isinstance(result.get('usage'), dict):
        events.append(_usage(result['usage'], len(events) + 1, aggregate=True))
    return result['result'], events


def dsh_events(output: str) -> list[AgentTraceEvent]:
    """Parse the selected fields of a DSH headless session log."""
    events = []
    names = {}
    turns = {}
    for row in _rows(output):
        step = len(events) + 1
        if row.get('type') == 'assistant/message':
            turn = _usage(row, step)
            if isinstance(row.get('text'), str):
                turn.payload['text'] = row['text']
            events.append(turn)
            if row.get('step') is not None:
                turns[(row.get('turn'), row['step'])] = step
        elif row.get('type') == 'tool/call':
            name = row.get('name') or 'tool'
            names[row.get('id')] = name
            events.append(
                _tool(
                    turns.get((row.get('turn'), row.get('step')), step),
                    name,
                    row.get('id'),
                    command=row.get('command'),
                    arguments=row.get('arguments'),
                    truncated=row.get('truncated') is True,
                )
            )
        elif row.get('type') == 'tool/result':
            uid = row.get('id')
            events.append(
                _tool(
                    step,
                    names.get(uid, 'tool'),
                    uid,
                    result=True,
                    error=row.get('is_error'),
                    output=row.get('output'),
                    truncated=row.get('truncated') is True,
                )
            )
    return events
