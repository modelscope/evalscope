"""Read Harbor trajectories without starting a trial or following external references."""

import hashlib
import json
from pathlib import Path
from typing import Any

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
