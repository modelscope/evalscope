"""Read Harbor trajectories without starting a trial or following external references."""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.request import url2pathname

from evalscope.api.agent import AgentTrace, EventType
from evalscope.api.messages import ChatMessage, ChatMessageAssistant, ChatMessageTool, ChatMessageUser
from evalscope.api.tool import ToolCall, ToolFunction

from .store import TraceNode, TraceRecord


def documents(path: Path) -> tuple[str, list[dict[str, Any]]]:
    """Normalize ATIF v1, v2 and v2 event streams with the optional upstream codec."""
    if path.suffix == '.json':
        doc = json.loads(path.read_bytes())
        if not isinstance(doc, dict) or not isinstance(doc.get('steps'), list):
            raise ValueError('Expected ATIF steps')
        return 'atif-v1', [doc]
    import atif
    from atif.v2 import AtifEventsDocument

    obj = atif.loads(path.read_bytes())
    events = isinstance(obj, AtifEventsDocument)
    if events:
        obj = atif.consolidate(obj)
    return ('atif-e-v2' if events else 'atif-v2'), [
        trajectory.model_dump(mode='json', exclude_none=True) for trajectory in atif.downgrade_to_v1(obj)
    ]


def trial_trajectory_from_uri(uri: str | None) -> Path | None:
    """Locate the trajectory for a local Harbor trial serialized with Path.as_uri()."""
    if not uri or not uri.startswith('file://'):
        return None
    try:
        directory = Path(url2pathname(uri[7:]))
    except OSError:
        return None
    if not directory.is_absolute():
        return None
    return trial_trajectory(directory / 'agent')


def trial_trajectory(directory: Path) -> Path | None:
    """Choose one complete representation, without double counting conversions."""
    for name in ('trajectory.json', 'trajectory.atif.jsonl', 'trajectory.atif-e.jsonl'):
        path = directory / name
        if path.is_file() and not path.is_symlink() and not directory.is_symlink():
            return path
    return None


def _append(nodes: list[TraceNode], doc: dict, root: str, parent: str | None) -> None:
    steps = doc['steps']
    agent = doc.get('agent') or {}
    header = {k: v for k, v in doc.items() if k not in ('steps', 'subagent_trajectories')}
    question = next((s.get('message') for s in steps if s.get('source') == 'user'), None)
    nodes.append(
        TraceNode(
            id=root,
            parent=parent,
            name=agent.get('name') or 'agent',
            kind='agent',
            data={'header': header, 'attributes': {'input.value': question}},
        )
    )
    for i, step in enumerate(steps):
        source = step.get('source', 'unknown')
        metrics = step.get('metrics') or {}
        key = f'{root}/s{i}'
        nodes.append(
            TraceNode(
                id=key,
                parent=root,
                name=source,
                kind='model' if source == 'agent' else 'message',
                data={
                    'step': step,
                    'token_usage': {'input': metrics.get('prompt_tokens'), 'output': metrics.get('completion_tokens')},
                },
            )
        )
        results = (step.get('observation') or {}).get('results') or []
        for j, call in enumerate(step.get('tool_calls') or []):
            matched = [
                r for r in results if r.get('source_call_id') and r['source_call_id'] == call.get('tool_call_id')
            ]
            error = matched[0].get('is_error') if len(matched) == 1 else None
            nodes.append(
                TraceNode(
                    id=f'{key}/t{j}',
                    parent=key,
                    name=call.get('function_name') or 'tool',
                    kind='tool',
                    data={'call': call},
                    success=not error if isinstance(error, bool) else None,
                )
            )
    for i, sub in enumerate(doc.get('subagent_trajectories') or []):
        _append(nodes, sub, f'{root}/a{i}', root)


def _attach_trial_children(path: Path, doc: dict, seen: set[str]) -> None:
    """Follow only verified sibling trajectories written by a local Harbor trial."""
    import re

    for step in doc['steps']:
        for result in (step.get('observation') or {}).get('results') or []:
            for ref in result.get('subagent_trajectory_ref') or []:
                name = ref.get('trajectory_path')
                session = ref.get('session_id')
                if not isinstance(name, str) or not session or name in seen or len(seen) >= 128:
                    continue
                if not re.fullmatch(r'trajectory\.[A-Za-z0-9_-]+\.json', name):
                    continue
                child = path.with_name(name)
                if child.is_symlink() or not child.is_file():
                    continue
                seen.add(name)
                try:
                    _, children = documents(child)
                except (OSError, ValueError):
                    continue
                nested = children[0]
                if nested.get('session_id') != session:
                    continue
                _attach_trial_children(child, nested, seen)
                doc.setdefault('subagent_trajectories', []).append(nested)


def read_atif(path: Path, attempt: str | None = None, *, trial: bool = False) -> list[TraceRecord]:
    """Retain explicit subagent ownership and unknown outcomes in imported evidence."""
    source, docs = documents(path)
    records = []
    for doc in docs:
        if trial and source == 'atif-v1':
            _attach_trial_children(path, doc, {path.name})
        nodes = []
        _append(nodes, doc, 'root', None)
        digest = hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()
        records.append(TraceRecord(source=source, trace_id=digest, attempt=attempt, nodes=nodes))
    return records


def project_atif(
    record: TraceRecord, *, environment: str | None = None, perf_metrics: list[Any] | None = None
) -> tuple[AgentTrace, list[ChatMessage]]:
    """Render the same turns for live trials and replay, keeping child agents and call IDs distinct."""
    root = record.nodes[0]
    trace = AgentTrace(framework=root.name, environment=environment, strategy=record.source)
    messages: list[ChatMessage] = []
    agents = {node.id: node.data['header'] for node in record.nodes if node.kind == 'agent'}
    turns = [node for node in record.nodes if 'step' in node.data]
    seen_ids: set[str] = set()
    perf_index = 0
    for index, node in enumerate(turns):
        step = node.data['step']
        ordinal = step.get('step_id', index) if len(agents) == 1 else index
        content = step.get('message') or ''
        if isinstance(content, list):
            content = '\n'.join(p['text'] for p in content if isinstance(p, dict) and isinstance(p.get('text'), str))
        timestamp = 0.0
        if step.get('timestamp'):
            try:
                timestamp = datetime.fromisoformat(step['timestamp']).timestamp()
            except (ValueError, TypeError, OverflowError):
                pass
        if node.kind != 'model':
            user = ChatMessageUser(content=content)
            messages.append(user)
            trace.add_event(
                step=ordinal,
                type=EventType.ENV_EXEC,
                message_id=user.id,
                payload={'source': node.name, 'node_id': node.id},
            ).timestamp = timestamp
            continue

        model = (agents[node.parent].get('agent') or {}).get('model_name')
        calls = []
        by_id = {}
        for i, call in enumerate(step.get('tool_calls') or []):
            raw_id = call.get('tool_call_id')
            # The UI indexes calls across the whole trace. Some providers restart IDs every turn.
            uid = raw_id or f'{node.id}/t{i}'
            if uid in seen_ids:
                uid = f'{node.id}/t{i}'
            seen_ids.add(uid)
            tool = ToolCall(
                id=uid,
                function=ToolFunction(
                    name=call.get('function_name') or 'bash_command', arguments=call.get('arguments') or {}
                ),
            )
            calls.append(tool)
            if raw_id:
                by_id[raw_id] = tool
        assistant = ChatMessageAssistant(
            content=content,
            model=model,
            tool_calls=calls or None,
            perf_metrics=perf_metrics[perf_index] if perf_metrics and perf_index < len(perf_metrics) else None,
        )
        messages.append(assistant)
        perf_index += 1
        usage = node.data['token_usage']
        trace.add_event(
            step=ordinal,
            type=EventType.MODEL_GENERATE,
            message_id=assistant.id,
            token_usage=usage if all(isinstance(v, int) for v in usage.values()) else None,
            payload={'node_id': node.id},
        ).timestamp = timestamp
        for tool in calls:
            trace.add_event(
                step=ordinal,
                type=EventType.TOOL_CALL,
                payload={
                    'node_id': node.id,
                    'id': tool.id,
                    'name': tool.function.name,
                    'arguments': tool.function.arguments,
                },
            ).timestamp = timestamp
        results = (step.get('observation') or {}).get('results') or []
        for i, result in enumerate(results):
            ref = result.get('source_call_id')
            # Harbor can return one combined observation for a batch of keystrokes.
            shared = not ref and len(results) == 1 and len(calls) > 1
            linked = by_id.get(ref)
            if not ref and i < len(calls):
                linked = calls[-1] if shared else calls[i]
            uid = linked.id if linked else None
            msg = ChatMessageTool(
                content=result.get('content') or '',
                tool_call_id=uid,
                function=linked.function.name if linked else 'bash_command',
            )
            messages.append(msg)
            trace.add_event(
                step=ordinal,
                type=EventType.TOOL_RESULT,
                message_id=msg.id,
                payload={'node_id': node.id, 'id': uid, 'error': result.get('is_error', 'unknown'), 'shared': shared},
            ).timestamp = timestamp

    metrics = agents[root.id].get('final_metrics') or {}
    if all(isinstance(metrics.get(k), int) for k in ('total_prompt_tokens', 'total_completion_tokens')):
        trace.add_event(
            step=len(turns),
            type=EventType.SUBMIT,
            token_usage={
                'input': metrics['total_prompt_tokens'],
                'output': metrics['total_completion_tokens'],
                'cached': metrics.get('total_cached_tokens') or 0,
            },
            payload={'node_id': root.id},
        ).timestamp = 0
    return trace, messages
