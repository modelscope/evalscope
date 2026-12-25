"""Transactional local storage for observations. No model or sandbox dependencies."""

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel, Field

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


class TraceNode(BaseModel):
    """A source-local span or event. Links are never treated as ownership edges."""

    id: str = Field(min_length=1, max_length=256)
    parent: str | None = None
    kind: str
    name: str
    start_ns: int = 0
    end_ns: int = 0
    success: bool | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class TraceRecord(BaseModel):
    """One source and optional explicit task-attempt binding."""

    source: str
    trace_id: str
    attempt: str | None = None
    nodes: list[TraceNode] = Field(min_length=1)

    @property
    def key(self) -> str:
        """Address a record without embedding input strings in filesystem paths."""
        return hashlib.sha256(json.dumps([self.source, self.trace_id, self.attempt]).encode()).hexdigest()

    @property
    def version(self) -> str:
        """Return an immutable content identity, independent of arrival order."""
        return hashlib.sha256(json.dumps(self.model_dump(), sort_keys=True, allow_nan=False).encode()).hexdigest()

    def select(self, root: str | None = None) -> 'TraceRecord':
        """Select descendants using explicit parent IDs, never timestamps."""
        by_id = {node.id: node for node in self.nodes}
        if not by_id or len(by_id) != len(self.nodes):
            raise ValueError('Empty or ambiguous trace')
        whole = root is None
        if whole:
            roots = [n for n in self.nodes if not n.parent]
            if len(roots) != 1 or any(n.parent and n.parent not in by_id for n in self.nodes):
                raise ValueError('Select an explicit root for disconnected traces')
            root = roots[0].id
        elif root not in by_id or by_id[root].kind != 'agent':
            raise ValueError('Choose an existing agent span')
        children: dict[str, list[str]] = {}
        for node in self.nodes:
            if node.parent:
                children.setdefault(node.parent, []).append(node.id)
        seen = set()
        pending = [root]
        while pending:
            key = pending.pop()
            if key in seen:
                raise ValueError('Cyclic trace')
            seen.add(key)
            pending.extend(children.get(key, []))
        if whole and len(seen) != len(by_id):
            raise ValueError('Disconnected or cyclic trace')
        return self.model_copy(
            update={'nodes': [by_id[root]] + [n for n in self.nodes if n.id in seen and n.id != root]}
        )


class TraceStore:
    """One SQLite store per project, with idempotent, atomic batch ingestion."""

    def __init__(self, directory: str | Path) -> None:
        folder = Path(directory)
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = folder / 'traces.sqlite3'
        with closing(sqlite3.connect(self.path)) as db:
            db.execute(
                'CREATE TABLE IF NOT EXISTS nodes (record TEXT,source TEXT,trace_id TEXT,attempt TEXT,span TEXT,payload TEXT,PRIMARY KEY(record,span))'
            )

    def put(self, records: Iterable[TraceRecord]) -> list[str]:
        """Reject conflicting duplicate IDs rather than changing previous evidence."""
        keys = {}
        with closing(sqlite3.connect(self.path)) as db, db:
            for record in records:
                key = record.key
                keys[key] = None
                for node in record.nodes:
                    payload = json.dumps(redact(node.model_dump()), sort_keys=True, allow_nan=False)
                    cursor = db.execute(
                        'INSERT OR IGNORE INTO nodes VALUES (?,?,?,?,?,?)',
                        (key, record.source, record.trace_id, record.attempt, node.id, payload),
                    )
                    if (
                        not cursor.rowcount
                        and db.execute(
                            'SELECT payload FROM nodes WHERE record=? AND span=?', (key, node.id)
                        ).fetchone()[0]
                        != payload
                    ):
                        raise ValueError('Conflicting span ID in existing trace')
        return list(keys)

    def records(self) -> list[dict[str, Any]]:
        """List summaries without materializing span bodies."""
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            return [
                {**dict(r), 'execution': json.loads(r['execution']) if r['execution'] else None}
                for r in db.execute(
                    """SELECT record AS key,source,trace_id,attempt,count(*) AS spans,
                       max(CASE WHEN span='root' THEN json_extract(payload, '$.data.execution') END) AS execution
                       FROM nodes GROUP BY record ORDER BY min(rowid) DESC"""
                )
            ]

    def read(self, key: str) -> TraceRecord:
        """Read a consistent snapshot."""
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute('SELECT source,trace_id,attempt,payload FROM nodes WHERE record=?', (key,)).fetchall()
        if not rows:
            raise KeyError('Unknown trace')
        source, trace_id, attempt, _ = rows[0]
        nodes = [TraceNode.model_validate_json(r[3]) for r in rows]
        # Native event ordinals preserve replay order, including buffered events recovered after a timeout.
        if source in ('cli', 'bridge', 'agent_loop', 'execution') and all(
            n.id == 'root' or n.id.isdecimal() for n in nodes
        ):
            nodes.sort(key=lambda n: -1 if n.id == 'root' else int(n.id))
        else:
            nodes.sort(key=lambda n: (n.start_ns, n.id))
        return TraceRecord(source=source, trace_id=trace_id, attempt=attempt, nodes=nodes)
