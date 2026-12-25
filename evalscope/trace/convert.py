"""Wire decoding and semantic projection are separate from storage and scoring."""

import base64
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from evalscope.api.agent.otel import _attributes
from evalscope.api.agent.trace import AgentTrace, AgentTraceEvent, EventType
from evalscope.api.messages import ChatMessage, ChatMessageAssistant, ChatMessageTool
from evalscope.api.tool import ToolCall, ToolFunction

from .store import TraceNode, TraceRecord


def decode_proto(payload: bytes) -> dict:
    """Convert OTLP/protobuf IDs to the same representation as OTLP/JSON."""
    from google.protobuf.json_format import MessageToDict
    from google.protobuf.message import DecodeError
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    try:
        obj = MessageToDict(ExportTraceServiceRequest.FromString(payload))
    except DecodeError as exc:
        raise ValueError('Invalid OTLP protobuf') from exc
    for resource in obj.get('resourceSpans', []):
        for scope in resource.get('scopeSpans', []):
            for span in scope.get('spans', []):
                for item in [span, *span.get('links', [])]:
                    for key in ('traceId', 'spanId', 'parentSpanId'):
                        if key in item:
                            item[key] = base64.b64decode(item[key]).hex()
    return obj


def _id(value: str, size: int) -> str:
    if (
        not isinstance(value, str)
        or len(value) != size
        or not re.fullmatch('[0-9a-fA-F]+', value)
        or not int(value, 16)
    ):
        raise ValueError('Invalid OTLP trace or span ID')
    return value.lower()


def otlp(envelope: dict, attempt: str | None = None) -> list[TraceRecord]:
    """Keep nested agents, overlapping calls, events, resources, links and unknown spans."""
    if not isinstance(envelope, dict) or not isinstance(envelope.get('resourceSpans'), list):
        raise ValueError('Expected OTLP resourceSpans')
    groups = defaultdict(list)
    for resource in envelope['resourceSpans']:
        for scope in resource.get('scopeSpans', []):
            for span in scope.get('spans', []):
                attrs = _attributes(span.get('attributes', []))
                op = str(attrs.get('gen_ai.operation.name') or attrs.get('openinference.span.kind', '')).lower()
                kind = {
                    'invoke_agent': 'agent',
                    'agent': 'agent',
                    'tool': 'tool',
                    'execute_tool': 'tool',
                    'chat': 'model',
                    'llm': 'model',
                    'generate_content': 'model',
                    'text_completion': 'model',
                }.get(op, 'other')
                code = span.get('status', {}).get('code', 0)
                code = {'STATUS_CODE_OK': 1, 'STATUS_CODE_ERROR': 2, 'STATUS_CODE_UNSET': 0}.get(code, code)
                success = {1: True, 2: False, 'STATUS_CODE_OK': True, 'STATUS_CODE_ERROR': False}.get(code)
                start, end = int(span.get('startTimeUnixNano', 0)), int(span.get('endTimeUnixNano', 0))
                if start < 0 or end and end < start:
                    raise ValueError('Invalid span timing')
                groups[_id(span['traceId'], 32)].append(
                    TraceNode(
                        id=_id(span['spanId'], 16),
                        parent=_id(span['parentSpanId'], 16) if span.get('parentSpanId') else None,
                        kind=kind,
                        name=span.get('name', op),
                        start_ns=start,
                        end_ns=end,
                        success=success,
                        data={
                            'attributes': attrs,
                            'resource': resource.get('resource', {}),
                            'scope': scope.get('scope', {}),
                            'events': span.get('events', []),
                            'links': span.get('links', []),
                            'status': code,
                        },
                    )
                )
    return [TraceRecord(source='otlp', trace_id=key, nodes=nodes, attempt=attempt) for key, nodes in groups.items()]


def native(trace: AgentTrace, attempt: str, source: str) -> TraceRecord:
    """Preserve native or bridge events without treating step numbers as remote request IDs."""
    root = TraceNode(id='root', name=trace.framework or source, kind='agent')
    nodes = [root]
    for i, event in enumerate(trace.events):
        data = event.model_dump(mode='json')
        kind = event.type.value
        success = None
        if kind == 'tool_result':
            kind = 'tool'
            if isinstance(event.payload.get('error'), bool):
                success = not event.payload['error']
        nodes.append(
            TraceNode(
                id=str(i),
                parent='root',
                kind=kind,
                name=event.payload.get('name') or event.type.value,
                start_ns=int(event.timestamp * 1e9),
                data=data,
                success=success,
            )
        )
    return TraceRecord(source=source, trace_id=trace.trial_id or attempt, attempt=attempt, nodes=nodes)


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


def _append_atif_turn(trace: AgentTrace, node: TraceNode, index: int) -> None:
    data = node.data
    step = data.get('step')
    if node.kind != 'model' or not isinstance(step, dict):
        return
    # ATIF already groups calls and observations by turn. Scope IDs to that turn.
    message = step.get('message')
    if isinstance(message, list):
        message = '\n'.join(
            part['text'] for part in message if isinstance(part, dict) and isinstance(part.get('text'), str)
        )
    if isinstance(message, str) and message:
        trace.add_event(step=index, type=EventType.MODEL_GENERATE, payload={'node_id': node.id, 'text': message})
    calls = step.get('tool_calls') or []
    results = (step.get('observation') or {}).get('results') or []
    ids = {}
    for i, call in enumerate(calls):
        uid = f'{node.id}/t{i}'
        if call.get('tool_call_id'):
            ids[call['tool_call_id']] = uid
        trace.add_event(
            step=index,
            type=EventType.TOOL_CALL,
            payload={
                'node_id': node.id,
                'id': uid,
                'name': call.get('function_name') or 'tool',
                'arguments': call.get('arguments', {}),
            },
        )
    for i, res in enumerate(results):
        ref = res.get('source_call_id')
        shared = not ref and len(results) == 1 and len(calls) > 1
        uid = ids.get(ref) if ref else f'{node.id}/t{len(calls) - 1 if shared else i}'
        trace.add_event(
            step=index,
            type=EventType.TOOL_RESULT,
            payload={
                'node_id': node.id,
                'id': uid,
                'output': res.get('content'),
                'error': res.get('is_error'),
                'shared': shared,
            },
        )


def recorded_message(attrs: dict, role: str) -> tuple[str, list[dict]]:
    """Read GenAI messages and preserve raw OpenInference answers, including JSON."""
    direction = 'input' if role == 'user' else 'output'
    raw = attrs.get(f'{direction}.value')
    fallback = raw if isinstance(raw, str) else ''
    value = attrs.get(f'gen_ai.{direction}.messages', raw)
    if isinstance(value, str):
        if not value.lstrip().startswith(('[', '{')):
            return value, []
        try:
            value = json.loads(value)
        except ValueError:
            return value, []
    if isinstance(value, dict):
        value = [value]
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(m, dict) and 'role' in m and ('parts' in m or 'content' in m) for m in value)
    ):
        return fallback, []
    texts, calls = [], []
    for message in value:
        if message['role'] != role:
            continue
        body = message.get('parts', message.get('content'))
        if isinstance(body, str):
            texts.append(body)
        elif isinstance(body, list):
            for part in body:
                if not isinstance(part, dict):
                    continue
                if part.get('type') == 'text':
                    texts.append(part.get('content', part.get('text')))
                elif part.get('type') == 'tool_call' and isinstance(part.get('id'), str):
                    calls.append(part)
    return '\n'.join(t for t in texts if isinstance(t, str)), calls


def timeline(record: TraceRecord) -> tuple[AgentTrace, list[ChatMessage]]:
    """Project stored evidence into the existing sample timeline, leaving raw nodes and scoring untouched."""
    root = next((n for n in record.nodes if n.kind == 'agent'), None)
    trace = AgentTrace(framework=root.name if root else record.source, strategy=record.source)
    requests: dict[str, tuple[int, dict] | None] = {}
    for index, node in enumerate(record.nodes, 1):
        data = node.data
        if data.get('type') in ('tool_call', 'tool_result', 'model_generate') and 'payload' in data:
            event = AgentTraceEvent.model_validate(data).model_copy(deep=True, update={'message_id': None})
            event.payload['node_id'] = node.id
            trace.add(event)
            continue
        if record.source.startswith('atif'):
            _append_atif_turn(trace, node, index)
            continue
        attrs = data.get('attributes', {})
        latency = (node.end_ns - node.start_ns) / 1e6 if node.end_ns and node.start_ns else None
        if node.kind == 'model':
            output, calls = recorded_message(attrs, 'assistant')
            for call in calls:
                # Only join unambiguous IDs. A model request alone does not prove execution.
                uid = call['id']
                requests[uid] = None if uid in requests else (index, call)
            model = attrs.get('gen_ai.request.model')
            usage = {}
            for key in ('input', 'output'):
                count = attrs.get(f'gen_ai.usage.{key}_tokens')
                if type(count) is int and count >= 0:
                    usage[key] = count
            trace.add_event(
                step=index,
                type=EventType.MODEL_GENERATE,
                latency_ms=latency,
                token_usage=usage or None,
                payload={'node_id': node.id, 'text': output, 'model': model if isinstance(model, str) else node.name},
            )
        if node.kind != 'tool':
            continue
        output = attrs.get('output.value', attrs.get('gen_ai.tool.call.result'))
        uid = attrs.get('gen_ai.tool.call.id')
        request = requests.get(uid) if isinstance(uid, str) else None
        step, call = request or (index, {})
        name = attrs.get('gen_ai.tool.name') or call.get('name')
        if not isinstance(name, str) or not name:
            name = node.name
        args = attrs.get('input.value', attrs.get('gen_ai.tool.call.arguments', call.get('arguments')))
        trace.add_event(
            step=step,
            type=EventType.TOOL_CALL,
            payload={
                'node_id': node.id,
                'id': node.id,
                'name': name,
                'arguments': args if args is not None else {},
            },
        )
        if node.end_ns or output is not None or node.success is not None:
            trace.add_event(
                step=step,
                type=EventType.TOOL_RESULT,
                latency_ms=latency,
                payload={
                    'node_id': node.id,
                    'id': node.id,
                    'name': name,
                    'output': output
                    if isinstance(output, str) or output is None
                    else json.dumps(output, ensure_ascii=False),
                    'error': None if node.success is None else not node.success,
                },
            )
    # Imported events may have no clock. Do not show the time of the HTTP read as execution time.
    if record.source.startswith(('atif', 'otlp')):
        times = {n.id: n.start_ns / 1e9 for n in record.nodes}
        for event in trace.events:
            event.timestamp = times[event.payload['node_id']]
    return trace, link_messages(trace)


def read_file(path: Path, attempt: str | None = None) -> list[TraceRecord]:
    """Read OTLP JSON, Collector JSONL, or binary protobuf."""
    if path.name.endswith(('.atif.jsonl', '.atif-e.jsonl')) or path.name == 'trajectory.json':
        from .atif import read_atif

        return read_atif(path, attempt)
    if path.suffix in ('.pb', '.protobuf'):
        return otlp(decode_proto(path.read_bytes()), attempt)
    raw = path.read_text(encoding='utf-8')
    try:
        envelopes = [json.loads(raw)]
    except json.JSONDecodeError:
        envelopes = [json.loads(line) for line in raw.splitlines() if line.strip()]
    return [record for envelope in envelopes for record in otlp(envelope, attempt)]


def capture(
    state: Any, directory: str, benchmark: str, *, harbor: bool, attempt: str | None = None, run: str = ''
) -> None:
    """Write an opt-in source record and link it to this particular attempt."""
    from .store import TraceStore

    trace = state.agent_trace
    source = (
        'cli'
        if trace.strategy == 'direct'
        else 'bridge'
        if trace.trial_id or trace.strategy == 'bridge'
        else 'atif'
        if harbor
        else 'agent_loop'
    )
    from uuid import uuid4

    attempt = attempt or f'{benchmark}:{state.sample_id}:{uuid4().hex}'
    record = native(trace, attempt, source)
    # Bridge and native observations live in the linked message, which is not part of the store.
    observations = {msg.id: msg for msg in state.messages if msg.id}
    for node in record.nodes:
        if not (msg := observations.get(node.data.get('message_id'))):
            continue
        payload = node.data['payload']
        if node.kind == 'model_generate' and msg.role == 'assistant':
            payload.setdefault('text', msg.text[:65536])
            payload.setdefault('model', msg.model)
        if node.kind == 'tool' and msg.role in ('tool', 'user') and 'output' not in payload and 'stdout' not in payload:
            text = msg.text
            payload['output'] = text[:65536]
            if len(text) > 65536:
                payload['truncated'] = True
    attrs = {'input.value': state.metadata.get('agent_instruction') or state.input_text}
    if state.output and not harbor:
        attrs['output.value'] = state.output.completion
    record.nodes[0].data = {'attributes': attrs}
    if source == 'atif':
        from .atif import read_atif, trial_trajectory

        uri = state.metadata.get('result', {}).get('trial_uri', '')
        if uri.startswith('file://'):
            path = trial_trajectory(Path(uri[7:]) / 'agent')
            if path:
                records = read_atif(path, attempt, trial=True)
                if len(records) == 1:
                    record = records[0]
    error = (state.metadata.get('result') or {}).get('exception_info') or {}
    details = record.nodes[0].data
    details['execution'] = {
        'benchmark': benchmark,
        'sample': str(state.sample_id),
        'run': run,
        'framework': trace.framework,
        'engine': trace.environment,
        'error': error.get('exception_type'),
        'task': Path(str(state.metadata.get('path') or '')).name,
    }
    if error:
        record.nodes[0].success = False
        if not any(n.kind == 'error' for n in record.nodes):
            record.nodes.append(
                TraceNode(
                    id='trial-error',
                    parent=record.nodes[0].id,
                    kind='error',
                    name=error.get('exception_type') or 'TrialError',
                    success=False,
                )
            )
    TraceStore(directory).put([record])
    state.metadata['trace_ref'] = {'key': record.key, 'attempt': attempt}


def capture_failure(
    directory: str,
    attempt: str,
    framework: str,
    engine: str | None,
    error: str,
    run: str,
    source: str,
    *,
    partial: tuple[AgentTraceEvent, ...] = (),
) -> None:
    """Record an exception that prevented creation of a TaskState."""
    from evalscope.api.agent.trace import failed_trace

    from .store import TraceStore

    trace = failed_trace(framework, engine, error, strategy=source, partial=partial)
    record = native(trace, attempt, source)
    benchmark, sample, _ = attempt.split(':', 2)
    record.nodes[0].data['execution'] = {
        'run': run,
        'benchmark': benchmark,
        'sample': sample,
        'framework': framework,
        'engine': engine,
        'error': error,
    }
    record.nodes[0].success = False
    TraceStore(directory).put([record])
