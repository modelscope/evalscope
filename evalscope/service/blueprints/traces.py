"""Opt-in, authenticated single-project OTLP intake and on-demand scoring."""

import gzip
import hmac
import io
import json
import os
import re
import sqlite3
import zlib
from pathlib import Path

from flask import Blueprint, Response, current_app, request
from werkzeug.exceptions import BadRequest

from evalscope.service.api_models.traces import TraceDetailResponse, TraceListResponse, TraceScoreResponse
from evalscope.service.responses import json_response
from evalscope.trace import TraceStore
from evalscope.trace.convert import decode_proto, otlp

bp_traces = Blueprint('traces', __name__)
_MAX = 8 * 1024 * 1024


def _directory() -> Path:
    return Path(
        os.getenv('EVALSCOPE_TRACE_DIR') or Path(current_app.config.get('OUTPUTS_ROOT') or 'outputs') / 'traces'
    )


@bp_traces.before_request
def _authorize() -> Response | None:
    token = os.getenv('EVALSCOPE_TRACE_TOKEN')
    if not token:
        return Response(status=404)
    if not hmac.compare_digest(request.headers.get('Authorization', '').encode(), f'Bearer {token}'.encode()):
        return Response(status=401)
    if request.content_length and request.content_length > _MAX:
        return Response(status=413)
    return None


@bp_traces.post('/v1/traces')
def receive() -> Response:
    """Accept OTLP/HTTP batches, returning only the protocol acknowledgement."""
    proto = request.mimetype == 'application/x-protobuf'
    if not proto and request.mimetype != 'application/json':
        return Response(status=415)
    encoding = request.headers.get('Content-Encoding', 'identity')
    if encoding not in ('identity', 'gzip'):
        return Response(status=415)
    raw = request.stream.read(_MAX + 1)
    if len(raw) > _MAX:
        return Response(status=413)
    try:
        if encoding == 'gzip':
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as compressed:
                raw = compressed.read(_MAX + 1)
            if len(raw) > _MAX:
                return Response(status=413)
        data = decode_proto(raw) if proto else json.loads(raw)
        if data != {}:
            attempt = request.headers.get('X-EvalScope-Attempt')
            if attempt and len(attempt) > 256:
                return Response(status=400)
            TraceStore(_directory()).put(otlp(data, attempt))
    except sqlite3.OperationalError:
        return Response(status=503, headers={'Retry-After': '2'})
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        RecursionError,
        OverflowError,
        EOFError,
        gzip.BadGzipFile,
        zlib.error,
    ):
        return Response(status=400)
    return Response(b'' if proto else b'{}', content_type=request.mimetype)


@bp_traces.get('/api/v1/traces')
def traces() -> Response:
    """List summaries without automatically scoring received spans."""
    return json_response(TraceListResponse, {'records': TraceStore(_directory()).records()})


@bp_traces.get('/api/v1/traces/<key>')
def detail(key: str) -> Response:
    """Show evidence for the selected record."""
    try:
        record = TraceStore(_directory()).read(key)
    except KeyError:
        return Response(status=404)
    data = {'version': record.version, 'nodes': record.model_dump()['nodes']}
    if request.args.get('timeline') == '1':
        from evalscope.report.data_frames import serialize_messages
        from evalscope.trace.convert import timeline

        trace, messages = timeline(record)
        data.update(agent_trace=trace.model_dump(mode='json'), messages=serialize_messages(messages))
    return json_response(TraceDetailResponse, data)


def _score(path: Path, directory: Path) -> dict:
    from evalscope.service.utils.process import serialize_result
    from evalscope.trace.evaluation import evaluate_snapshot

    return serialize_result(evaluate_snapshot(path, directory))


@bp_traces.post('/api/v1/traces/score')
def score() -> Response:
    """Freeze an explicit selection and score it in the existing worker process."""
    from evalscope.trace.evaluation import Evidence, snapshot

    directory = _directory()
    store = TraceStore(directory)
    try:
        data = request.get_json()
        if isinstance(data, dict) and 'snapshot' in data:
            digest = data['snapshot']
            if not re.fullmatch('[a-f0-9]{64}', digest) or 'records' in data:
                return Response(status=400)
            path = directory / 'snapshots' / f'{digest}.json'
            if not path.is_file():
                return Response(status=404)
            from evalscope.trace.evaluation import read_snapshot

            read_snapshot(path)
            return _review(path, directory)
        selections = data['records']
        if not isinstance(selections, list) or not 1 <= len(selections) <= 100:
            return Response(status=400)
        rows = []
        for selection in selections:
            record = store.read(selection['key'])
            if selection.get('version', record.version) != record.version:
                return Response(status=409)
            rows.append(
                Evidence(
                    record=record,
                    version=record.version,
                    root=selection.get('root'),
                    reference=selection.get('reference'),
                    usage_record=store.read(selection['usage_key']) if selection.get('usage_key') else None,
                )
            )
        path = snapshot(rows, directory / 'snapshots')
    except (BadRequest, KeyError, TypeError, ValueError, AttributeError):
        return Response(status=400)
    return _review(path, directory)


def _review(path: Path, directory: Path) -> Response:
    from evalscope.service.utils.process import run_in_subprocess

    reports = run_in_subprocess(_score, path, directory / 'reviews')
    return json_response(TraceScoreResponse, {'snapshot': path.stem, 'reports': reports})
