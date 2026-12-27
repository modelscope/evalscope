"""Read single-agent OTLP recordings for custom, offline scorers."""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from evalscope.api.agent.trace import AgentTrace, AgentTraceEvent, EventType
from evalscope.api.evaluator.inference_result import InferenceResult
from evalscope.api.messages import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
)
from evalscope.api.model import ModelOutput, ModelUsage
from evalscope.api.tool import ToolCall, ToolFunction

_INPUT = 'gen_ai.input.messages'
_OUTPUT = 'gen_ai.output.messages'
_OPERATION = 'gen_ai.operation.name'
_CHAT = {'chat', 'text_completion', 'generate_content'}


def _value(value: dict) -> Any:
    if len(value) != 1:
        raise ValueError('Expected one OTLP AnyValue variant')
    kind, data = next(iter(value.items()))
    if kind == 'arrayValue':
        return [_value(item) for item in data.get('values', [])]
    if kind == 'kvlistValue':
        return _attributes(data.get('values', []))
    if kind == 'intValue':
        return int(data)
    if kind in {'stringValue', 'boolValue', 'doubleValue', 'bytesValue'}:
        return data
    raise ValueError(f'Unsupported OTLP AnyValue {kind!r}')


def _attributes(items: list[dict]) -> dict:
    attrs = {}
    for item in items:
        key = item['key']
        if key in attrs:
            raise ValueError(f'Duplicate attribute {key!r}')
        attrs[key] = _value(item['value'])
    return attrs


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Expected non-empty text')
    return value


def _text_message(entries: list, role: str) -> str:
    if len(entries) != 1 or entries[0]['role'] != role:
        raise ValueError(f'Expected one recorded {role} message')
    parts = entries[0]['parts']
    if not all(part['type'] == 'text' for part in parts):
        raise ValueError(f'Expected text-only {role} message')
    return _text(''.join(part['content'] for part in parts))


def _result_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)


def _assistant(entry: dict, tool_arguments: dict[str, Any]) -> ChatMessageAssistant:
    if entry['role'] != 'assistant':
        raise ValueError('Expected assistant output')
    texts, calls = [], []
    for part in entry['parts']:
        if part['type'] == 'text':
            texts.append(part['content'])
        elif part['type'] == 'tool_call':
            call_id = _text(part['id'])
            calls.append(
                ToolCall(
                    id=call_id,
                    function=ToolFunction(
                        name=_text(part['name']),
                        arguments=part.get('arguments', tool_arguments.get(call_id, {})),
                    ),
                )
            )
        else:
            raise ValueError(f'Unsupported assistant part {part["type"]!r}')
    return ChatMessageAssistant(content=''.join(texts), tool_calls=calls or None)


def _failed(span: dict) -> bool:
    return span.get('status', {}).get('code') in (2, 'STATUS_CODE_ERROR') or any(
        event.get('name') == 'exception' for event in span.get('events', [])
    )


class _Transcript:
    def __init__(self, trace_id: str, question: str, tool_arguments: dict[str, Any]) -> None:
        self.trace = AgentTrace(framework='otel-import', trial_id=trace_id)
        self.question = question
        self.messages: list[ChatMessage] = [ChatMessageUser(content=question)]
        self.calls: dict[str, ToolCall] = {}
        self.tool_arguments = tool_arguments
        self.context_call_ids: set[str] = set()
        self.observations: dict[str, ChatMessageTool] = {}
        self.step = -1

    def event(self, kind: EventType, timestamp: int, message: ChatMessage | None = None, **fields: Any) -> None:
        self.trace.add(
            AgentTraceEvent(
                step=max(0, self.step),
                type=kind,
                timestamp=timestamp / 1e9,
                message_id=message.id if message else None,
                **fields,
            )
        )

    def assistant(self, message: ChatMessageAssistant, timestamp: int, span_id: str) -> None:
        self.messages.append(message)
        for call in message.tool_calls or []:
            if call.id in self.calls:
                raise ValueError(f'Duplicate call {call.id!r}')
            if call.id in self.context_call_ids:
                raise ValueError(f'Call ID {call.id!r} is already used in the input history')
            self.calls[call.id] = call
            self.event(
                EventType.TOOL_CALL,
                timestamp,
                message,
                payload={
                    'id': call.id,
                    'name': call.function.name,
                    'arguments': call.function.arguments,
                    'span_id': span_id,
                },
            )

    def observation(self, call_id: str, value: Any, timestamp: int) -> None:
        text = _result_text(value)
        if call_id in self.observations:
            if text != self.observations[call_id].text:
                raise ValueError(f'Conflicting results for call {call_id!r}')
            return
        message = ChatMessageTool(content=text, tool_call_id=call_id)
        self.observations[call_id] = message
        self.messages.append(message)
        self.event(
            EventType.TOOL_RESULT,
            timestamp,
            message,
            payload={'id': call_id, 'name': self.calls[call_id].function.name, 'preview': text[:500]},
        )

    def tool(self, span: dict, data: dict, begin: int, finish: int) -> None:
        call_id = _text(data['gen_ai.tool.call.id'])
        if _failed(span):
            raise ValueError(f'Failed tool call {call_id!r} requires error-aware scoring')
        if call_id not in self.calls:
            name = _text(data['gen_ai.tool.name'])
            fn = ToolFunction(name=name, arguments=data.get('gen_ai.tool.call.arguments', {}))
            self.assistant(
                ChatMessageAssistant(content='', tool_calls=[ToolCall(id=call_id, function=fn)]), begin, span['spanId']
            )
        else:
            recorded = self.calls[call_id].function
            completed = ToolFunction(
                name=data.get('gen_ai.tool.name', recorded.name),
                arguments=data.get('gen_ai.tool.call.arguments', recorded.arguments),
            )
            if completed != recorded:
                raise ValueError(f'Conflicting tool details for call {call_id!r}')
        if 'gen_ai.tool.call.result' in data:
            self.observation(call_id, data['gen_ai.tool.call.result'], finish)

    def merge_history(self, data: dict, begin: int) -> None:
        # Match re-sent history in order. Preserve new instructions and tool messages.
        cursor = 0
        entries = data.get(_INPUT, [])
        question_index = next(
            (i for i, e in enumerate(entries) if e['role'] == 'user' and _text_message([e], 'user') == self.question),
            0,
        )
        for position, entry in enumerate(entries):
            role = entry['role']
            if role == 'tool':
                for part in entry['parts']:
                    if part['type'] != 'tool_call_response':
                        raise ValueError('Expected tool_call_response')
                    call_id = _text(part['id'])
                    if call_id not in self.calls:
                        self.context_call_ids.add(call_id)
                        continue
                    if position < question_index:
                        raise ValueError(f'Tool result for {call_id!r} precedes the recorded question')
                    self.observation(call_id, part['response'], begin)
                    index = self.messages.index(self.observations[call_id])
                    if index < cursor:
                        raise ValueError('Conflicting tool observation order in model history')
                    cursor = index + 1
                continue
            if role == 'assistant':
                msg = _assistant(entry, self.tool_arguments)
                if msg.tool_calls:
                    # Re-sent calls are context. Only model output and execute_tool spans establish a call.
                    self.context_call_ids.update(c.id for c in msg.tool_calls if c.id not in self.calls)
                    continue
            elif role in {'user', 'system'}:
                cls = ChatMessageUser if role == 'user' else ChatMessageSystem
                msg = cls(content=_text_message([entry], role))
            else:
                raise ValueError(f'Unsupported role {role!r}')
            if position < question_index and role != 'system':
                continue
            if (
                role == 'system'
                and self.step == 0
                and len(self.messages) == cursor + 1
                and self.messages[-1].role == 'user'
            ):
                self.messages.insert(cursor, msg)
                cursor += 1
                continue
            for index in range(cursor, len(self.messages)):
                old = self.messages[index]
                if (
                    old.role == role
                    and old.content == msg.content
                    and getattr(old, 'tool_calls', None) == getattr(msg, 'tool_calls', None)
                ):
                    cursor = index + 1
                    break
            else:
                self.messages.append(msg)
                cursor = len(self.messages)

    def chat(self, span_id: str, data: dict, begin: int, finish: int) -> None:
        self.merge_history(data, begin)
        outputs = data.get(_OUTPUT, [])
        if len(outputs) > 1:
            raise ValueError('Ambiguous model candidates')
        message = _assistant(outputs[0], self.tool_arguments) if outputs else None
        usage = {
            name: data[field]
            for name, field in (('input', 'gen_ai.usage.input_tokens'), ('output', 'gen_ai.usage.output_tokens'))
            if field in data
        }
        if any(type(count) is not int or count < 0 for count in usage.values()):
            raise ValueError('Expected non-negative integer token usage')
        if len(usage) == 2:
            usage['total'] = usage['input'] + usage['output']
        self.event(
            EventType.MODEL_GENERATE, finish, message, latency_ms=(finish - begin) / 1e6, token_usage=usage or None
        )
        if message:
            self.assistant(message, finish, span_id)

    def finish(self, answer: str, end: int, model: str) -> InferenceResult:
        if missing := self.calls.keys() - self.observations.keys():
            raise ValueError(f'Missing tool results for {sorted(missing)}')
        # A partial sum would understate the recorded cost. Keep per-chat
        # evidence even when a complete aggregate is unavailable.
        counts = [e.token_usage or {} for e in self.trace.events if e.type == EventType.MODEL_GENERATE]
        if counts and all('total' in usage for usage in counts):
            self.trace.total_usage = ModelUsage(
                input_tokens=sum(usage['input'] for usage in counts),
                output_tokens=sum(usage['output'] for usage in counts),
                total_tokens=sum(usage['total'] for usage in counts),
            )
        output = ModelOutput.from_content(model=model, content=answer)
        last = self.messages[-1]
        if not isinstance(last, ChatMessageAssistant) or last.tool_calls or last.text != answer:
            self.messages.append(output.message)
        self.event(EventType.RUN_END, end, self.messages[-1])
        return InferenceResult(output=output, messages=self.messages, trace=self.trace)


def _recording(spans: list[dict], model: str) -> tuple[tuple[str, str], InferenceResult]:
    by_id = {span['spanId']: span for span in spans}
    if len(by_id) != len(spans):
        raise ValueError('Duplicate span ID')
    attrs = {span_id: _attributes(span.get('attributes', [])) for span_id, span in by_id.items()}
    roots = [span for span in spans if attrs[span['spanId']].get(_OPERATION) == 'invoke_agent']
    if len(roots) != 1:
        raise ValueError('Expected one invoke_agent span')
    root = roots[0]
    root_id = root['spanId']
    root_attrs = attrs[root_id]
    case_id = root_attrs['evalscope.sample_id']
    if type(case_id) not in (int, str) or not str(case_id).strip():
        raise ValueError('Expected a sample ID')
    key = (_text(root_attrs.get('evalscope.subset', 'default')), str(case_id))
    start, end = int(root['startTimeUnixNano']), int(root['endTimeUnixNano'])
    if _failed(root) or end <= 0 or end < start:
        raise ValueError(f'{key}: incomplete agent invocation')
    question = _text_message(root_attrs.get(_INPUT, []), 'user')
    answer = _text_message(root_attrs.get(_OUTPUT, []), 'assistant')
    tool_arguments = {
        _text(data['gen_ai.tool.call.id']): data['gen_ai.tool.call.arguments']
        for data in attrs.values()
        if data.get(_OPERATION) == 'execute_tool' and 'gen_ai.tool.call.arguments' in data
    }
    transcript = _Transcript(root['traceId'], question, tool_arguments)
    transcript.event(EventType.RUN_START, start, payload={'sample_id': key[1], 'subset': key[0], 'question': question})
    previous_end = start
    for span in sorted(spans, key=lambda s: int(s['startTimeUnixNano'])):
        span_id = span['spanId']
        data = attrs[span_id]
        operation = data.get(_OPERATION)
        if operation not in _CHAT and operation != 'execute_tool':
            continue
        parent = span.get('parentSpanId')
        seen = {span_id}
        while parent != root_id:
            if parent not in by_id or parent in seen:
                raise ValueError(f'Cannot bind span {span_id} to agent invocation')
            seen.add(parent)
            parent = by_id[parent].get('parentSpanId')
        begin, finish = int(span['startTimeUnixNano']), int(span['endTimeUnixNano'])
        if not start <= begin <= finish <= end:
            raise ValueError(f'Incomplete or out-of-run span {span_id}')

        if begin < previous_end:
            raise ValueError(f'Overlapping model/tool spans are unsupported: {span_id}')
        previous_end = finish
        if operation == 'execute_tool':
            transcript.tool(span, data, begin, finish)
        else:
            transcript.step += 1
            if _failed(span):
                transcript.event(
                    EventType.ERROR,
                    finish,
                    payload={'span_id': span_id, 'message': span.get('status', {}).get('message')},
                )
            transcript.chat(span_id, data, begin, finish)
    return key, transcript.finish(answer, end, model)


def read_recordings(path: Path, model: str) -> dict[tuple[str, str], InferenceResult]:
    """Read OTLP JSON or Collector JSONL and index complete runs by subset and recorded sample ID."""
    groups = defaultdict(list)
    files = sorted(path.glob('*.otlp.json')) if path.is_dir() else [path]
    for file in files:
        raw = file.read_text(encoding='utf-8')
        try:
            try:
                envelopes = [json.loads(raw)]
            except json.JSONDecodeError:
                envelopes = [json.loads(line) for line in raw.splitlines() if line.strip()]
            for envelope in envelopes:
                for resource in envelope['resourceSpans']:
                    for scope in resource['scopeSpans']:
                        for span in scope['spans']:
                            groups[_text(span['traceId'])].append(span)
        except (AttributeError, KeyError, ValueError, TypeError) as exc:
            raise ValueError(f'Invalid OTLP export {file}: {exc}') from exc
    if not groups:
        raise ValueError(f'No recorded runs in {path}')
    results = {}
    for trace_id, spans in groups.items():
        try:
            key, result = _recording(spans, model)
            if key in results:
                raise ValueError(f'Multiple runs for {key}')
        except (AttributeError, KeyError, ValueError, TypeError) as exc:
            raise ValueError(f'Trace {trace_id}: {exc}') from exc
        results[key] = result
    return results
