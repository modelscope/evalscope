"""Historical perf-run archive: discovery, view-models, charts, request paging.

This module holds all the non-HTTP logic behind the ``/api/v1/perf/*`` archive
endpoints so the Flask blueprint stays thin (route parsing + JSON/error
translation only). Functions raise :class:`PerfArchiveError` with an HTTP status
so the blueprint can map failures to responses uniformly.

Loading is metadata-only by default (summary + percentiles); per-request DB rows
are read lazily and page-by-page (see :func:`query_request_page`) so list/detail
endpoints never pull entire historical request tables into memory.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
from datetime import datetime
from types import SimpleNamespace
from typing import Dict, List, Optional

from evalscope.constants import PLOTLY_CDN_URL
from evalscope.perf.utils.perf_constants import Metrics
from evalscope.perf.utils.report.perf_data import _SLA_DIR_RE, _is_perf_run_name
from evalscope.perf.utils.report.summary import (
    build_basic_info,
    build_best_config,
    build_recommendations,
    build_run_config,
    build_summary_table,
    has_mixed_prompt_lengths,
    is_embedding,
    percentile_table_columns,
)
from evalscope.utils.logger import get_logger
from evalscope.utils.uri_utils import sanitize_endpoint

from .utils import recorded_start_time

logger = get_logger()

# Closed-loop and open-loop directory markers (mirror perf_data.py). SLA probe patterns live in perf_data.
_PARALLEL_RE = re.compile(r'^parallel_(\d+)_number_(\d+)(?:_prompt_(\d+(?:_\d+)?))?$')
_RATE_RE = re.compile(r'^rate_(-?[\d.]+)_number_(\d+)(?:_prompt_(\d+(?:_\d+)?))?$')
# Bound recursive scan depth so large output trees stay cheap to walk.
MAX_SCAN_DEPTH = 3

# Sweep chart_type -> (builder attr, needs is_embedding flag). One point per run.
SWEEP_CHARTS = {
    'latency': ('build_latency_chart', False),
    'ttft': ('build_ttft_chart', False),
    'tpot': ('build_tpot_chart', False),
    'rps': ('build_rps_chart', False),
    'throughput': ('build_throughput_chart', True),
    'success': ('build_success_chart', False),
}

# Per-run request-detail chart_type -> tab label from build_request_detail_tabs.
REQUEST_CHARTS = {
    'req_latency': 'Latency',
    'req_ttft_tpot': 'TTFT / TPOT / ITL',
    'req_tokens': 'Tokens',
    'req_success': 'Success',
}

# Per-run percentile chart_type -> index into build_percentile_chart() tuple.
PERCENTILE_CHARTS = {'percentile_latency': 0, 'percentile_token': 1}


class PerfArchiveError(Exception):
    """Domain error carrying an HTTP status for the blueprint to translate."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


# ------------------------------------------------------------------
# Discovery / path resolution
# ------------------------------------------------------------------


def is_run_dir(entry_path: str) -> bool:
    """Return True when *entry_path* is a perf-run directory.

    A perf-run directory contains ``perf_report.html``, at least one
    ``parallel_*_number_*`` / ``rate_*_number_*`` sub-directory with
    ``benchmark_summary.json``, or an ``sla_tuning/`` directory whose
    ``sla_<variable>_<value>_run_<i>`` children hold that summary.
    """
    if os.path.isfile(os.path.join(entry_path, 'perf_report.html')):
        return True
    try:
        for child in os.listdir(entry_path):
            if not (_PARALLEL_RE.match(child) or _RATE_RE.match(child)):
                continue
            if os.path.isfile(os.path.join(entry_path, child, 'benchmark_summary.json')):
                return True
        tuning_dir = os.path.join(entry_path, 'sla_tuning')
        if os.path.isdir(tuning_dir):
            for child in os.listdir(tuning_dir):
                if not _SLA_DIR_RE.match(child):
                    continue
                if os.path.isfile(os.path.join(tuning_dir, child, 'benchmark_summary.json')):
                    return True
    except OSError:
        return False
    return False


def scan_perf_runs(root: str) -> List[str]:
    """Recursively discover perf-run directories under *root* (bounded depth).

    Returns a sorted (desc) list of paths relative to *root*. Covers both the
    CLI layout (``<ts>/<model>/``) and the service layout (``<task_id>/perf/``)
    because both share the same marker files.
    """
    if not root or not os.path.isdir(root):
        return []

    root = os.path.abspath(root)
    root_real = os.path.realpath(root)
    found: List[str] = []

    def _walk(current: str, depth: int) -> None:
        if depth > MAX_SCAN_DEPTH:
            return
        try:
            entries = sorted(os.listdir(current))
        except OSError:
            return
        for name in entries:
            entry_path = os.path.join(current, name)
            if not os.path.isdir(entry_path):
                continue
            # Reject entries whose realpath escapes the outputs root (e.g. via a
            # symlink pointing outside the tree) to avoid reading foreign files.
            if not os.path.realpath(entry_path).startswith(root_real + os.sep):
                continue
            if is_run_dir(entry_path):
                found.append(os.path.relpath(entry_path, root))
                # Do not descend further: its children are individual runs.
                continue
            _walk(entry_path, depth + 1)

    _walk(root, 0)
    return sorted(found, reverse=True)


def extract_timestamp(rel_path: str, abs_path: str) -> str:
    """Return when a perf run started: its task manifest, its id, a dated path segment, or finally its mtime.

    Service-launched runs live in ``<task_id>/perf``: the task manifest and the ``perf_<epoch ms>`` id are one
    level above the run directory. The directory mtime changes when outputs are copied or restored, so it is
    only a last resort.
    """
    segments = rel_path.replace('\\', '/').split('/')
    task_dir = os.path.normpath(abs_path)
    for _ in segments[1:]:
        task_dir = os.path.dirname(task_dir)
    recorded = recorded_start_time(segments[0], task_dir if os.path.basename(task_dir) == segments[0] else None)
    if recorded:
        return recorded
    for seg in segments:
        for fmt in ('%Y%m%d_%H%M%S', '%Y%m%d'):
            try:
                return datetime.strptime(seg, fmt).isoformat()
            except ValueError:
                continue
    try:
        return datetime.fromtimestamp(os.path.getmtime(abs_path)).isoformat()
    except OSError:
        return ''


def resolve_run_dir(root: str, rel_path: str) -> Optional[str]:
    """Resolve *rel_path* against *root*, rejecting path traversal.

    Returns the absolute directory path, or ``None`` when the resolved path
    escapes *root* or is not a directory.
    """
    root_real = os.path.realpath(root)
    target = os.path.realpath(os.path.join(root_real, rel_path))
    if target != root_real and not target.startswith(root_real + os.sep):
        return None
    if not os.path.isdir(target):
        return None
    return target


def _load_runs(run_dir: str, *, with_requests: bool = False):
    """Load runs from *run_dir* via RunLoader (lazy import to avoid cycles).

    Defaults to metadata-only loading; per-request DB rows are skipped unless
    *with_requests* is set.
    """
    from evalscope.perf.utils.report.perf_data import RunLoader

    return RunLoader.load_all(run_dir, with_requests=with_requests)


def _find_run(runs, run_name: str):
    """Return the RunData whose dir_name matches *run_name* (regex-validated), or None."""
    if not _is_perf_run_name(run_name):
        return None
    for r in runs:
        if r.dir_name == run_name:
            return r
    return None


def _artifact_dirs(parent: str, run) -> List[str]:
    """Absolute probe directories for one loaded point.

    An aggregated SLA point lists every repeat in ``source_dirs``. A normal
    sweep run has only its own directory.
    """
    names = run.source_dirs or [run.dir_name]
    return [os.path.join(parent, name) for name in names]


# ------------------------------------------------------------------
# View-models
# ------------------------------------------------------------------


def _build_identity_metadata(args_dict: dict) -> dict:
    """Return explicit identity plus a sanitized endpoint host for web views."""
    metadata = {}

    provider = args_dict.get('provider')
    if isinstance(provider, str) and provider.strip():
        metadata['provider'] = provider.strip()

    protocol = args_dict.get('protocol')
    if isinstance(protocol, str) and protocol.strip():
        metadata['protocol'] = protocol.strip()

    alias = args_dict.get('alias')
    if isinstance(alias, str) and alias.strip():
        metadata['alias'] = alias.strip()

    endpoint = sanitize_endpoint(args_dict.get('url'))
    if endpoint:
        metadata['api_host'] = endpoint

    return metadata


def _weighted_avg_tokens(run_dir: str, runs) -> tuple[Optional[float], Optional[float]]:
    """Average input/output tokens per request across runs, weighted by successes.

    Falls back to a simple mean when no run has succeeded requests. Returns
    ``(None, None)`` when historical summaries do not contain token fields, so
    callers can distinguish missing data from a legitimate zero-token value.
    """
    token_runs = []
    for run in runs:
        raw = None
        for artifact_dir in _artifact_dirs(run_dir, run):
            try:
                with open(os.path.join(artifact_dir, 'benchmark_summary.json'), 'r', encoding='utf-8') as f:
                    candidate = json.load(f)
            except Exception:
                continue
            if not isinstance(candidate, dict):
                continue
            if (
                Metrics.AVERAGE_INPUT_TOKENS_PER_REQUEST in candidate
                and Metrics.AVERAGE_OUTPUT_TOKENS_PER_REQUEST in candidate
            ):
                raw = candidate
                break
        if raw is None:
            continue
        token_runs.append(run)

    if not token_runs:
        return None, None

    total_weight = sum(r.summary.succeed_requests for r in token_runs)
    if total_weight > 0:
        avg_in = sum(r.summary.avg_input_tokens * r.summary.succeed_requests for r in token_runs) / total_weight
        avg_out = sum(r.summary.avg_output_tokens * r.summary.succeed_requests for r in token_runs) / total_weight
    else:
        avg_in = sum(r.summary.avg_input_tokens for r in token_runs) / len(token_runs)
        avg_out = sum(r.summary.avg_output_tokens for r in token_runs) / len(token_runs)
    return round(avg_in, 1), round(avg_out, 1)


def build_run_summary(rel_path: str, abs_path: str) -> Optional[dict]:
    """Build lightweight list-item metadata for one perf-run directory."""
    runs = _load_runs(abs_path, with_requests=False)
    has_html = os.path.isfile(os.path.join(abs_path, 'perf_report.html'))
    if not runs:
        if not has_html:
            return None
        return {
            'path': rel_path,
            'model': os.path.basename(rel_path.rstrip('/')),
            'api_type': '',
            'dataset': '',
            'num_runs': 0,
            'total_requests': 0,
            'success_rate': 0.0,
            'best_rps': 0.0,
            'best_latency': 0.0,
            'is_embedding': False,
            'has_html': has_html,
            'timestamp': extract_timestamp(rel_path, abs_path),
        }

    first_args = runs[0].args or {}
    identity = _build_identity_metadata(first_args)
    api_type = first_args.get('api', '')
    total_requests = sum(r.summary.total_requests for r in runs)
    total_succeed = sum(r.summary.succeed_requests for r in runs)
    success_rate = round(total_succeed / total_requests * 100, 1) if total_requests else 0.0
    best_rps = max(r.summary.request_throughput for r in runs)
    valid_lat = [value for r in runs if (value := r.summary.measured_average('avg_latency')) is not None]
    best_latency = min(valid_lat) if valid_lat else 0.0
    avg_input_tokens, avg_output_tokens = _weighted_avg_tokens(abs_path, runs)

    summary = {
        'path': rel_path,
        'model': first_args.get('model', first_args.get('model_id', 'N/A')),
        'api_type': api_type,
        'dataset': first_args.get('dataset', ''),
        'num_runs': len(runs),
        'total_requests': total_requests,
        'success_rate': success_rate,
        'best_rps': round(best_rps, 4),
        'best_latency': round(best_latency, 4),
        'is_embedding': is_embedding(api_type),
        'has_html': has_html,
        'timestamp': extract_timestamp(rel_path, abs_path),
        'concurrency': sorted({r.parallel for r in runs if r.parallel > 0}),
        **identity,
    }
    if avg_input_tokens is not None and avg_output_tokens is not None:
        summary['avg_input_tokens'] = avg_input_tokens
        summary['avg_output_tokens'] = avg_output_tokens
    return summary


def list_run_summaries(root: str) -> List[dict]:
    """Scan *root* and return list-item metadata for every perf run (sorted desc)."""
    root_abs = os.path.abspath(root)
    runs: List[dict] = []
    for rel_path in scan_perf_runs(root_abs):
        try:
            meta = build_run_summary(rel_path, os.path.join(root_abs, rel_path))
        except Exception as e:
            logger.warning(f'Skipping unreadable perf run {rel_path}: {e}')
            continue
        if meta is not None:
            runs.append(meta)
    runs.sort(key=lambda x: x['timestamp'], reverse=True)
    return runs


def build_run_detail(root: str, rel_path: str) -> dict:
    """Build native-render metadata for a single perf-run directory."""
    from evalscope.perf.utils.report.perf_data import RunLoader

    run_dir = resolve_run_dir(root, rel_path)
    if run_dir is None:
        raise PerfArchiveError('Invalid path', 400)

    runs = _load_runs(run_dir, with_requests=False)
    if not runs:
        raise PerfArchiveError(f'No perf runs found under: {rel_path}', 404)

    first_args = runs[0].args or {}
    identity = _build_identity_metadata(first_args)
    api_type = first_args.get('api', '')
    is_emb = is_embedding(api_type)
    input_only = Metrics.is_input_only(api_type)
    request_counts = [RunLoader.count_request_samples_across(_artifact_dirs(run_dir, run)) for run in runs]
    summary_columns, summary_rows = build_summary_table(runs, input_only, request_counts)

    basic_info = dict(build_basic_info(first_args, runs, input_only))
    if identity.get('provider'):
        basic_info['Provider'] = identity['provider']
    if identity.get('protocol'):
        basic_info['Protocol'] = identity['protocol']
    if identity.get('api_host'):
        basic_info['API Host'] = identity['api_host']

    return {
        'path': rel_path,
        'model': first_args.get('model', first_args.get('model_id', 'N/A')),
        'api_type': api_type,
        'dataset': first_args.get('dataset', 'N/A'),
        'alias': identity.get('alias'),
        'generated_at': extract_timestamp(rel_path, run_dir),
        'basic_info': basic_info,
        'configuration': build_run_config(first_args, runs),
        'summary_columns': summary_columns,
        'summary_rows': summary_rows,
        'total_requests': sum(run.summary.total_requests for run in runs),
        'best_config': dict(build_best_config(runs)),
        'recommendations': build_recommendations(runs),
        'mixed_prompt_lengths': has_mixed_prompt_lengths(runs),
        'num_runs': len(runs),
        'is_embedding': is_emb,
        'has_html': os.path.isfile(os.path.join(run_dir, 'perf_report.html')),
    }


def list_run_items(root: str, rel_path: str) -> List[dict]:
    """List individual runs (parallel_*/rate_*) within a perf-run directory.

    Request counts come from a cheap ``COUNT(*)`` per run rather than loading
    every request row.
    """
    from evalscope.perf.utils.report.perf_data import RunLoader

    run_dir = resolve_run_dir(root, rel_path)
    if run_dir is None:
        raise PerfArchiveError('Invalid path', 400)

    runs = _load_runs(run_dir, with_requests=False)
    items: List[dict] = []
    for r in runs:
        pct = r.percentiles.to_list()
        num_requests = RunLoader.count_requests_across(_artifact_dirs(run_dir, r))
        items.append(
            {
                'dir_name': r.dir_name,
                'name': r.name,
                'parallel': r.parallel,
                'number': r.number,
                'rate': r.rate,
                'total_requests': r.summary.total_requests,
                'succeed_requests': r.summary.succeed_requests,
                'success_rate': r.success_rate,
                'num_requests': num_requests,
                'has_requests': num_requests > 0,
                'percentile_columns': percentile_table_columns(r, pct),
                'percentile_rows': [list(p.values()) for p in pct],
            }
        )
    return items


def query_request_page(
    root: str,
    rel_path: str,
    run_name: str,
    status: Optional[str],
    page: int,
    page_size: int,
) -> dict:
    """Return a paginated page of per-request records for one run (DB-backed)."""
    from evalscope.perf.utils.report.perf_data import RunLoader

    run_dir = resolve_run_dir(root, rel_path)
    if run_dir is None:
        raise PerfArchiveError('Invalid path', 400)
    if not _is_perf_run_name(run_name):
        raise PerfArchiveError(f'Run not found: {run_name}', 404)
    sub_dir = os.path.join(run_dir, run_name)
    if not os.path.isdir(sub_dir):
        raise PerfArchiveError(f'Run not found: {run_name}', 404)

    status = status if status in ('success', 'failed') else None
    page = max(1, page)
    page_size = max(1, min(500, page_size))
    offset = (page - 1) * page_size

    # Only SLA points span more than one database. Ordinary sweeps stay a single query.
    matched = None
    if run_name.replace('\\', '/').startswith('sla_tuning/'):
        matched = _find_run(_load_runs(run_dir, with_requests=False), run_name)
    if matched is not None and matched.source_dirs:
        artifact_dirs = _artifact_dirs(run_dir, matched)
        records, total = RunLoader.query_requests_across(artifact_dirs, status=status, offset=offset, limit=page_size)
        db_total = RunLoader.count_requests_across(artifact_dirs) if status else total
    else:
        records, total = RunLoader.query_requests(sub_dir, status=status, offset=offset, limit=page_size)
        # Unfiltered row count drives has_db; avoid an extra query when unfiltered.
        db_total = RunLoader.count_requests(sub_dir) if status else total

    optional = {'Reasoning': 'reasoning_tokens', 'Text': 'text_tokens', 'Finish': 'finish_reason'}
    extras = {k: v for k, v in optional.items() if any(getattr(r, v) is not None for r in records)}
    rows = []
    for i, r in enumerate(records):
        rows.append(
            {
                '#': offset + i + 1,
                'Latency(s)': round(r.latency, 3),
                'TTFT(ms)': round(r.first_chunk_latency, 1) if r.first_chunk_latency is not None else None,
                'TPOT(ms)': round(r.time_per_output_token, 1) if r.time_per_output_token is not None else None,
                'Prompt': r.prompt_tokens,
                'Completion': r.completion_tokens,
                'Success': 'OK' if r.success else 'FAIL',
                **{k: getattr(r, v) for k, v in extras.items()},
            }
        )

    return {
        'columns': ['#', 'Latency(s)', 'TTFT(ms)', 'TPOT(ms)', 'Prompt', 'Completion', 'Success', *extras],
        'rows': rows,
        'total': total,
        'page': page,
        'page_size': page_size,
        'has_db': db_total > 0,
    }


# ------------------------------------------------------------------
# Charts
# ------------------------------------------------------------------


def wrap_chart_html(div: str) -> str:
    """Wrap a Plotly <div> into a standalone HTML page that fills the iframe.

    The Plotly graph div is emitted with ``height:100%``; without giving the
    html/body and the wrapping div a definite height it collapses to Plotly's
    default size and overflows the fixed-height iframe (scrollbars + clipping).
    Forcing the full chain to 100% height and hiding overflow makes the chart
    fill the iframe cleanly.
    """
    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8">'
        f'<script src="{PLOTLY_CDN_URL}" charset="utf-8"></script>'
        '<style>'
        'html,body{margin:0;padding:0;background:transparent;height:100%;width:100%;overflow:hidden;}'
        'body>div{height:100%;width:100%;}'
        '.plotly-graph-div,.js-plotly-plot{width:100%!important;height:100%!important;}'
        '</style>'
        f'</head><body>{div}</body></html>'
    )


def render_chart(root: str, rel_path: str, chart_type: str, run_name: Optional[str], theme: str) -> str:
    """Render one chart (sweep or per-run) as standalone Plotly HTML."""
    known = set(SWEEP_CHARTS) | set(REQUEST_CHARTS) | set(PERCENTILE_CHARTS)
    if chart_type not in known:
        raise PerfArchiveError(f'Unknown chart_type: {chart_type}', 400)

    run_dir = resolve_run_dir(root, rel_path)
    if run_dir is None:
        raise PerfArchiveError('Invalid path', 400)

    from evalscope.perf.utils.report import perf_charts
    from evalscope.perf.utils.report.perf_data import RunLoader

    runs = _load_runs(run_dir, with_requests=False)
    if not runs:
        raise PerfArchiveError(f'No perf runs found under: {rel_path}', 404)
    input_only = Metrics.is_input_only((runs[0].args or {}).get('api', ''))
    if input_only and chart_type in ('ttft', 'tpot', 'req_ttft_tpot', 'percentile_token'):
        raise PerfArchiveError('Token-generation timings are not applicable to input-only APIs', 404)

    if chart_type in SWEEP_CHARTS:
        if has_mixed_prompt_lengths(runs):
            raise PerfArchiveError('Load trends require a single prompt range', 400)
        builder_name, needs_emb = SWEEP_CHARTS[chart_type]
        builder = getattr(perf_charts, builder_name)
        div = builder(runs, input_only, theme=theme) if needs_emb else builder(runs, theme=theme)
    else:
        # Per-run charts require a specific run sub-directory.
        if not run_name:
            raise PerfArchiveError('run is required for this chart_type', 400)
        run = _find_run(runs, run_name)
        if run is None:
            raise PerfArchiveError(f'Run not found: {run_name}', 404)
        if chart_type in PERCENTILE_CHARTS:
            charts = perf_charts.build_percentile_chart(run, input_only, theme=theme)
            div = charts[PERCENTILE_CHARTS[chart_type]]
        else:
            requests = RunLoader.load_requests_across(_artifact_dirs(run_dir, run))
            label = REQUEST_CHARTS[chart_type]
            tabs = perf_charts.build_request_detail_tabs(
                run.model_copy(update={'requests': requests}), input_only, theme=theme
            )
            div = next((t['chart'] for t in tabs if t['label'] == label), '')
        if not div:
            raise PerfArchiveError('Chart not available for this run', 404)

    return wrap_chart_html(div)


def _positive_int(value) -> Optional[int]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number <= 0 or not number.is_integer():
        return None
    return int(number)


def _fixed_input_length(runs, rel_path: str) -> int:
    lengths = set()
    for run in runs:
        args = run.args or {}
        if str(args.get('dataset', '')).strip().lower() != 'random':
            raise PerfArchiveError(f'Input-length comparison requires the random dataset: {rel_path}', 400)
        if run.is_open_loop or run.parallel <= 0:
            raise PerfArchiveError(f'Input-length comparison requires closed-loop concurrency runs: {rel_path}', 400)
        min_length = _positive_int(args.get('min_prompt_length'))
        max_length = _positive_int(args.get('max_prompt_length'))
        if min_length is None or min_length != max_length:
            raise PerfArchiveError(
                f'Input-length comparison requires equal positive prompt-length limits: {rel_path}', 400
            )
        lengths.add(min_length)
    if len(lengths) != 1:
        raise PerfArchiveError(f'Input-length configuration is inconsistent within: {rel_path}', 400)
    return lengths.pop()


def render_compare_chart(
    root: str,
    rel_paths: List[str],
    chart_type: str,
    theme: str,
    x_axis: str = 'workload',
) -> str:
    """Overlay a single sweep metric across multiple perf-run directories."""
    if chart_type not in SWEEP_CHARTS:
        raise PerfArchiveError(f'Unknown chart_type: {chart_type}', 400)
    if x_axis not in ('workload', 'input_length'):
        raise PerfArchiveError(f'Unknown x_axis: {x_axis}', 400)

    from evalscope.perf.utils.report import perf_charts

    series = []
    input_length_points = []
    input_modes = set()
    point_keys = set()
    for rel in rel_paths:
        run_dir = resolve_run_dir(root, rel)
        if run_dir is None:
            raise PerfArchiveError(f'Invalid path: {rel}', 400)
        runs = _load_runs(run_dir, with_requests=False)
        if not runs:
            if x_axis == 'input_length':
                raise PerfArchiveError(f'No perf runs found under: {rel}', 404)
            continue
        first_args = runs[0].args or {}
        if x_axis == 'workload' and has_mixed_prompt_lengths(runs):
            raise PerfArchiveError(f'Load trends require a single prompt range: {rel}', 400)
        input_modes.add(Metrics.is_input_only(first_args.get('api', '')))
        model = first_args.get('model', first_args.get('model_id', rel))
        identity = _build_identity_metadata(first_args)
        display_name = identity.get('alias') or model
        series.append((display_name, runs))

        if x_axis == 'input_length':
            input_length = _fixed_input_length(runs, rel)
            for run in runs:
                key = (input_length, run.parallel)
                if key in point_keys:
                    raise PerfArchiveError(
                        f'Duplicate input-length and concurrency combination: {input_length}, C={run.parallel}',
                        400,
                    )
                point_keys.add(key)
                input_length_points.append((input_length, run.parallel, run))
    if not series:
        raise PerfArchiveError('No perf runs found for the given paths', 404)
    if len(input_modes) > 1:
        raise PerfArchiveError('Cannot compare input-only and token-generation runs in the same chart', 400)
    input_only = input_modes.pop()
    if input_only and chart_type in ('ttft', 'tpot'):
        raise PerfArchiveError('Token-generation timings are not applicable to input-only APIs', 404)

    if x_axis == 'input_length':
        div = perf_charts.build_input_length_compare_chart(
            input_length_points,
            chart_type,
            is_embedding=input_only,
            theme=theme,
        )
    else:
        div = perf_charts.build_compare_chart(
            series,
            chart_type,
            is_embedding=input_only,
            theme=theme,
        )
    return wrap_chart_html(div)


# ------------------------------------------------------------------
# History report
# ------------------------------------------------------------------


def ensure_history_report(root: str, rel_path: str) -> str:
    """Return the path to the run's HTML report, generating it lazily if absent."""
    run_dir = resolve_run_dir(root, rel_path)
    if run_dir is None:
        raise PerfArchiveError('Invalid path', 400)

    report_file = os.path.join(run_dir, 'perf_report.html')
    from evalscope.perf.utils.report.generate_report import gen_perf_html_report, is_current_perf_report

    if is_current_perf_report(report_file):
        return report_file

    runs = _load_runs(run_dir, with_requests=False)
    if not runs:
        if os.path.isfile(report_file):
            return report_file
        raise PerfArchiveError(f'No perf runs found under: {rel_path}', 404)

    api_type = (runs[0].args or {}).get('api', '')
    out_path = gen_perf_html_report(run_dir, {}, SimpleNamespace(api=api_type))
    if not out_path or not os.path.isfile(out_path):
        raise PerfArchiveError('Failed to generate perf report', 500)
    return out_path


def delete_run(root: str, rel_path: str) -> None:
    """Delete a perf-run directory under *root*, rejecting unsafe targets.

    Raises :class:`PerfArchiveError` (400) when the path escapes *root*, is the
    root itself, or is not a recognized perf-run directory. Empty parent
    directories left behind (e.g. the CLI ``<timestamp>/`` level) are pruned up
    to, but excluding, *root*.
    """
    run_dir = resolve_run_dir(root, rel_path)
    if run_dir is None:
        raise PerfArchiveError('Invalid path', 400)
    root_real = os.path.realpath(root)
    if run_dir == root_real:
        raise PerfArchiveError('Refusing to delete the outputs root', 400)
    if not is_run_dir(run_dir):
        raise PerfArchiveError('Not a perf run directory', 400)
    shutil.rmtree(run_dir)
    logger.info(f'Deleted perf run directory: {run_dir}')

    # Prune now-empty ancestors so timestamp/task husks don't accumulate.
    parent = os.path.dirname(run_dir)
    while parent != root_real and parent.startswith(root_real + os.sep):
        try:
            os.rmdir(parent)  # Fails (and stops) when the directory is not empty.
        except OSError:
            break
        parent = os.path.dirname(parent)
