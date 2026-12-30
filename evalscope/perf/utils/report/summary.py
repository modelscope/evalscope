"""Public helpers for building perf-run summary view-models.

These builders operate purely on :class:`~evalscope.perf.utils.perf_models.RunData`
aggregates (summary + percentiles) and never touch the per-request DB rows, so
they are cheap to call from both the HTML report generator
(:mod:`evalscope.perf.utils.report.generate_report`) and the web-service archive
endpoints. Promoting them to this public module lets both render identical
Basic-Info / summary-table / recommendations without importing private
underscored helpers.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

from evalscope.metrics.semantics import format_perf_value, resolve_perf_semantics
from evalscope.perf.utils.perf_constants import Metrics, PercentileMetrics
from evalscope.utils.uri_utils import sanitize_endpoint

if TYPE_CHECKING:
    from evalscope.perf.utils.perf_models import RunData

AVERAGED_PERCENTILE_LABEL = 'Percentile (values averaged across runs)'

_CONFIG_COLUMNS = [
    ('concurrency', 'Conc.', None),
    ('request_rate', 'Rate', None),
    ('min_prompt_length', 'Min Prompt Length', None),
    ('max_prompt_length', 'Max Prompt Length', None),
]
_COMMON_METRIC_COLUMNS = [
    ('time_taken', 'Test Duration (s)', Metrics.TIME_TAKEN_FOR_TESTS),
    ('request_throughput', 'RPS', Metrics.REQUEST_THROUGHPUT),
    ('avg_latency', 'Avg Lat.(s)', Metrics.AVERAGE_LATENCY),
    ('p99_latency', 'P99 Lat.(s)', PercentileMetrics.LATENCY),
]
_INPUT_TOKEN_AVERAGE = ('avg_input_tokens', 'Avg Input Tokens / Request', Metrics.AVERAGE_INPUT_TOKENS_PER_REQUEST)
_OUTPUT_TOKEN_AVERAGE = ('avg_output_tokens', 'Avg Output Tokens / Request', Metrics.AVERAGE_OUTPUT_TOKENS_PER_REQUEST)
_TOKEN_AVERAGE_KEYS = (_INPUT_TOKEN_AVERAGE[0], _OUTPUT_TOKEN_AVERAGE[0])
_ITL_AVERAGE = ('avg_itl', 'Avg ITL(ms)', Metrics.AVERAGE_INTER_TOKEN_LATENCY)
_DECODE_THROUGHPUT = ('decode_throughput', 'Decode (tok/s) @ Avg TPOT', PercentileMetrics.DECODE_THROUGHPUT)
_EMBEDDING_METRIC_COLUMNS = [
    ('input_token_throughput', 'Avg Inp.TPS', Metrics.INPUT_TOKEN_THROUGHPUT),
    _INPUT_TOKEN_AVERAGE,
]
_GENERATION_METRIC_COLUMNS = [
    ('avg_ttft', 'Avg TTFT(ms)', Metrics.AVERAGE_TIME_TO_FIRST_TOKEN),
    ('p99_ttft', 'P99 TTFT(ms)', PercentileMetrics.TTFT),
    ('avg_tpot', 'Avg TPOT(ms)', Metrics.AVERAGE_TIME_PER_OUTPUT_TOKEN),
    ('p99_tpot', 'P99 TPOT(ms)', PercentileMetrics.TPOT),
    _ITL_AVERAGE,
    ('avg_steady_itl', 'Avg Steady ITL(ms)', Metrics.AVERAGE_STEADY_INTER_TOKEN_LATENCY),
    ('p99_steady_itl', 'P99 Steady ITL(ms)', PercentileMetrics.STEADY_ITL),
    ('avg_pd_handoff_latency', 'Avg PD Handoff(ms)', Metrics.AVERAGE_PD_HANDOFF_LATENCY),
    ('p99_pd_handoff_latency', 'P99 PD Handoff(ms)', PercentileMetrics.PD_HANDOFF_LATENCY),
    ('avg_pd_handoff_overhead', 'Avg PD Overhead(ms)', Metrics.AVERAGE_PD_HANDOFF_OVERHEAD),
    ('p99_pd_handoff_overhead', 'P99 PD Overhead(ms)', PercentileMetrics.PD_HANDOFF_OVERHEAD),
    ('output_token_throughput', 'Gen. tok/s', Metrics.OUTPUT_TOKEN_THROUGHPUT),
    _DECODE_THROUGHPUT,
    _INPUT_TOKEN_AVERAGE,
    _OUTPUT_TOKEN_AVERAGE,
]
_SUCCESS_COLUMN = ('success_rate', 'Success Rate', 'success_rate')
# Columns kept when at least one run recorded a value; runs without it render '—'.
_PRESENCE_GATED_KEYS = (
    'min_prompt_length',
    'max_prompt_length',
    'time_taken',
    *_TOKEN_AVERAGE_KEYS,
    _ITL_AVERAGE[0],
    _DECODE_THROUGHPUT[0],
)
# Optional generation metrics a run reports only when measured: summary attribute
# -> the column keys it owns.
_OPTIONAL_SUMMARY_COLUMNS = {
    'avg_tpot': ('avg_tpot', 'p99_tpot', 'decode_throughput'),
    'avg_pd_handoff_latency': ('avg_pd_handoff_latency', 'p99_pd_handoff_latency'),
    'avg_pd_handoff_overhead': ('avg_pd_handoff_overhead', 'p99_pd_handoff_overhead'),
    'avg_steady_itl': ('avg_steady_itl', 'p99_steady_itl'),
}


def _cell(field_key: str, value: Optional[float], include_unit: bool = False) -> str:
    """Format one perf table cell through the semantics registry."""
    return format_perf_value(value, field_key, include_unit=include_unit)


def _decode_tokens_per_second(avg_tpot_ms: Optional[float]) -> Optional[float]:
    """Per-request decode speed implied by the recorded average TPOT (1 / avg TPOT).

    The Runs/Percentiles view scores each streamed request as ``1 / TPOT``; the
    summary cell reports the same quantity at the run's average TPOT. ``None``
    when TPOT was not recorded or has no decode phase (non-stream runs, TPOT 0).
    """
    if avg_tpot_ms is None or avg_tpot_ms <= 0:
        return None
    return 1000.0 / avg_tpot_ms


def _measured_itl(summary) -> Optional[float]:
    """Avg ITL as a recorded measurement, mapping the 0 ms sentinel to missing.

    The pipeline writes ``Avg ITL (ms) = 0.0`` when a run has no inter-token
    interval (pure non-stream, one-token replies, all-failed); a genuine
    0.00 ms average is not physically realizable, so 0 is a sentinel rather
    than a measurement. New runs omit the field instead; this mapping keeps
    historical summaries from presenting the sentinel as a real 0 ms.
    """
    value = summary.measured_average('avg_itl')
    if value == 0:
        return None
    return value


def is_embedding(api_type: str) -> bool:
    """Return True when *api_type* indicates an embedding / rerank model."""
    return Metrics.is_embedding_or_rerank(api_type)


def build_basic_info(
    args_dict: dict,
    runs: list,
    is_embedding_flag: bool,
) -> OrderedDict:
    """Produce the key/value pairs shown in the Overview › Basic Information card."""
    info: OrderedDict = OrderedDict()
    info['Model'] = args_dict.get('model', args_dict.get('model_id', 'N/A'))
    alias = args_dict.get('alias')
    if isinstance(alias, str) and alias.strip():
        info['Alias'] = alias.strip()
    info['API Type'] = args_dict.get('api', 'N/A')
    info['Dataset'] = args_dict.get('dataset', 'N/A')
    endpoint = sanitize_endpoint(args_dict.get('url'))
    if endpoint:
        info['Endpoint'] = endpoint

    total_req = sum(r.summary.total_requests for r in runs)
    succeed = sum(r.summary.succeed_requests for r in runs)
    total_time = sum(r.summary.time_taken for r in runs)

    info['Total Requests'] = f'{total_req:,}'
    info['Succeed Requests'] = f'{succeed:,}'
    info['Total Test Time'] = _cell(Metrics.TIME_TAKEN_FOR_TESTS, total_time, include_unit=True)

    if is_embedding_flag:
        total_input = sum(r.summary.avg_input_tokens * r.summary.succeed_requests for r in runs)
        info['Total Input Tokens'] = f'{total_input:,.0f}'
    else:
        total_output = sum(r.summary.avg_output_tokens * r.summary.succeed_requests for r in runs)
        info['Total Output Tokens'] = f'{total_output:,.0f}'

    return info


def build_run_config(args_dict: dict, runs: list | None = None) -> dict[str, str]:
    """Show workload settings without attributing global defaults to replayed requests."""
    if args_dict.get('dataset') == 'workload_trace':
        return {key: str(args_dict[key]) for key in ('api', 'dataset') if args_dict.get(key) is not None}
    fields = (
        'api',
        'dataset',
        'parallel',
        'number',
        'rate',
        'max_tokens',
        'min_tokens',
        'max_prompt_length',
        'min_prompt_length',
    )
    configuration = {key: str(args_dict[key]) for key in fields if args_dict.get(key) is not None}
    if runs and len(runs) > 1:
        configuration['parallel'] = ', '.join(str(run.parallel) for run in runs)
        configuration['number'] = ', '.join(str(run.number) for run in runs)
        configuration['rate'] = ', '.join(str(run.summary.request_rate) for run in runs)
        for key in ('dataset', 'max_prompt_length', 'min_prompt_length'):
            values = list(dict.fromkeys(str((getattr(run, 'args', None) or {}).get(key)) for run in runs))
            if len(values) > 1:
                configuration[key] = ', '.join(values)
    return configuration


def _summary_specs(is_embedding_flag: bool) -> list:
    """Return ordered summary-column specifications for the API type."""
    specs = _CONFIG_COLUMNS + _COMMON_METRIC_COLUMNS
    if is_embedding_flag:
        specs += _EMBEDDING_METRIC_COLUMNS + [_SUCCESS_COLUMN]
    else:
        specs += _GENERATION_METRIC_COLUMNS + [_SUCCESS_COLUMN]
    return specs


def _summary_values(run: Any, is_embedding_flag: bool, show_prompt_length: bool = False) -> Dict[str, Optional[float]]:
    """Return unformatted summary values keyed by stable API field names."""
    summary = run.summary
    run_args = getattr(run, 'args', None) or {}
    values = {
        'concurrency': summary.concurrency,
        'request_rate': summary.request_rate,
        'min_prompt_length': run_args.get('min_prompt_length') if show_prompt_length else None,
        'max_prompt_length': run_args.get('max_prompt_length') if show_prompt_length else None,
        'time_taken': summary.measured_average('time_taken'),
        'request_throughput': summary.request_throughput,
        'avg_latency': summary.measured_average('avg_latency'),
        'p99_latency': run.get_p99('latency'),
    }
    if is_embedding_flag:
        values.update(
            {
                'input_token_throughput': summary.input_token_throughput,
                'avg_input_tokens': summary.measured_average('avg_input_tokens'),
            }
        )
    else:
        avg_ttft = summary.measured_average('avg_ttft')
        values.update(
            {
                'avg_ttft': avg_ttft,
                'p99_ttft': run.get_p99('ttft') if avg_ttft is not None else None,
                'avg_tpot': summary.avg_tpot,
                'p99_tpot': _measured_p99_tpot(run),
                'avg_itl': _measured_itl(summary),
                'avg_steady_itl': summary.avg_steady_itl,
                'p99_steady_itl': run.get_p99('steady_itl'),
                'avg_pd_handoff_latency': summary.avg_pd_handoff_latency,
                'p99_pd_handoff_latency': run.get_p99('pd_handoff_latency'),
                'avg_pd_handoff_overhead': summary.avg_pd_handoff_overhead,
                'p99_pd_handoff_overhead': run.get_p99('pd_handoff_overhead'),
                'output_token_throughput': summary.output_token_throughput,
                'decode_throughput': _decode_tokens_per_second(summary.avg_tpot),
                'avg_input_tokens': summary.measured_average('avg_input_tokens'),
                'avg_output_tokens': summary.measured_average('avg_output_tokens'),
            }
        )
    values['success_rate'] = run.success_rate
    return values


def _summary_sample_counts(run: Any, request_counts: Optional[Dict[str, int]] = None) -> Dict[str, int]:
    """Return the effective observation count for every summary metric."""
    summary = run.summary
    request_counts = request_counts or {}
    total = request_counts.get('total', summary.total_requests)
    successful = request_counts.get('successful', summary.succeed_requests)
    stream_successful = request_counts.get('stream_successful')
    if stream_successful is None:
        stream_successful = min(successful, summary.stream_requests) if summary.stream_requests > 0 else successful
    generation_successful = stream_successful if stream_successful > 0 else successful
    ttft_samples = request_counts.get('ttft', generation_successful)

    return {
        'time_taken': 1,
        'request_throughput': successful,
        'avg_latency': successful,
        'p99_latency': successful,
        'input_token_throughput': successful,
        'avg_input_tokens': successful,
        'avg_ttft': ttft_samples,
        'p99_ttft': ttft_samples,
        'avg_tpot': generation_successful,
        'p99_tpot': generation_successful,
        'avg_itl': generation_successful,
        'decode_throughput': generation_successful,
        'avg_steady_itl': generation_successful,
        'p99_steady_itl': generation_successful,
        'avg_pd_handoff_latency': generation_successful,
        'p99_pd_handoff_latency': generation_successful,
        'avg_pd_handoff_overhead': generation_successful,
        'p99_pd_handoff_overhead': generation_successful,
        'output_token_throughput': successful,
        'avg_output_tokens': successful,
        'success_rate': total,
    }


def _measured_p99_tpot(run: RunData) -> Optional[float]:
    """P99 TPOT, or None when the run (or an aggregated SLA point) has no measured TPOT."""
    if not any(row.tpot is not None for row in run.percentiles.rows):
        return None
    return run.get_p99('tpot')


def p99_display_label(label: str, runs: Sequence[RunData]) -> str:
    """Qualify P99 values that summarize repeated SLA runs."""
    if not any(run.repeats > 1 for run in runs):
        return label
    if all(run.repeats > 1 for run in runs):
        return f'Avg of per-run {label}'
    return f'{label} (avg of per-run P99s for repeated SLA points)'


def percentile_table_columns(run: RunData, rows: List[Dict[str, Any]]) -> List[str]:
    """Label the percentile column according to how its values were computed."""
    if not rows:
        return []
    return [
        AVERAGED_PERCENTILE_LABEL if run.repeats > 1 and key == PercentileMetrics.PERCENTILES else key
        for key in rows[0]
    ]


def build_summary_table(
    runs: list,
    is_embedding_flag: bool,
    request_counts: Optional[List[Optional[Dict[str, int]]]] = None,
) -> tuple:
    """Build a structured, unformatted cross-run summary table."""
    show_prompt_length = has_mixed_prompt_lengths(runs) or any(
        '_prompt_' in getattr(run, 'dir_name', '') for run in runs
    )
    specs = _summary_specs(is_embedding_flag)
    values_by_run = [_summary_values(run, is_embedding_flag, show_prompt_length=show_prompt_length) for run in runs]
    specs = [
        spec
        for spec in specs
        if spec[0] not in _PRESENCE_GATED_KEYS or any(values[spec[0]] is not None for values in values_by_run)
    ]
    if not is_embedding_flag:
        for attr, keys in _OPTIONAL_SUMMARY_COLUMNS.items():
            if not all(getattr(r.summary, attr) is not None for r in runs):
                specs = [spec for spec in specs if spec[0] not in keys]

    semantics = resolve_perf_semantics(field_key for _, _, field_key in specs if field_key is not None)
    columns: List[Dict[str, Any]] = [
        {
            'key': key,
            'label': p99_display_label(label, runs) if key.startswith('p99_') else label,
            'semantics': semantics.get(field_key) if field_key is not None else None,
        }
        for key, label, field_key in specs
    ]
    # Keep values and sample counts aligned with the surviving columns.
    kept_keys = {key for key, _, _ in specs}
    rows = []
    for index, (run, values) in enumerate(zip(runs, values_by_run)):
        counts = _summary_sample_counts(run, request_counts[index] if request_counts else None)
        rows.append(
            {
                'values': {key: value for key, value in values.items() if key in kept_keys},
                'sample_counts': {
                    key: count if values[key] is not None else 0 for key, count in counts.items() if key in kept_keys
                },
            }
        )
    return columns, rows


def format_summary_rows(columns: list, rows: list) -> List[List[str]]:
    """Format structured summary rows for the standalone HTML report."""
    all_specs = (
        _CONFIG_COLUMNS
        + _COMMON_METRIC_COLUMNS
        + _EMBEDDING_METRIC_COLUMNS
        + _GENERATION_METRIC_COLUMNS
        + [_SUCCESS_COLUMN]
    )
    field_keys = {key: field_key for key, _, field_key in all_specs}
    formatted_rows: List[List[str]] = []
    for row in rows:
        formatted_row = []
        for column in columns:
            key = column['key']
            value = row['values'][key]
            if key in ('min_prompt_length', 'max_prompt_length') and value is None:
                formatted_row.append('—')
            elif key in ('concurrency', 'request_rate') and value == -1:
                formatted_row.append('INF')
            elif key in ('concurrency', 'min_prompt_length', 'max_prompt_length'):
                formatted_row.append(str(int(value)))
            elif key == 'request_rate':
                formatted_row.append(f'{value:g}')
            else:
                formatted_row.append(_cell(field_keys[key], value, include_unit=key == 'success_rate'))
        formatted_rows.append(formatted_row)
    return formatted_rows


def build_best_config(runs: list) -> OrderedDict:
    """Return best-RPS and lowest-latency configurations."""
    if not runs:
        return OrderedDict()

    best: OrderedDict = OrderedDict()

    best_rps = max(runs, key=lambda r: r.summary.request_throughput)
    best['Highest RPS'] = (
        f'{best_rps.name} ({_cell(Metrics.REQUEST_THROUGHPUT, best_rps.summary.request_throughput, include_unit=True)})'
    )

    best_lat = min(
        (r for r in runs if r.summary.measured_average('avg_latency') is not None),
        key=lambda r: r.summary.avg_latency,
        default=None,
    )
    if best_lat is not None:
        best['Lowest Latency'] = (
            f'{best_lat.name} ({_cell(Metrics.AVERAGE_LATENCY, best_lat.summary.avg_latency, include_unit=True)})'
        )

    return best


def _int_bound(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _prompt_length_bounds(run: Any) -> Optional[Tuple[Optional[int], Optional[int]]]:
    """Return recorded ``(min, max)`` prompt bounds or fall back to ``_prompt_`` suffix."""
    args = getattr(run, 'args', None) or {}
    min_len = _int_bound(args.get('min_prompt_length'))
    max_len = _int_bound(args.get('max_prompt_length'))
    if min_len is not None or max_len is not None:
        return (min_len, max_len)

    dir_name = getattr(run, 'dir_name', '') or ''
    _, sep, suffix = dir_name.partition('_prompt_')
    if sep and suffix:
        parts = suffix.split('_')
        if len(parts) == 1 and parts[0].isdigit():
            val = int(parts[0])
            return (val, val)
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            return (int(parts[0]), int(parts[1]))
    return None


def has_mixed_prompt_lengths(runs: list) -> bool:
    """Load trends require a single prompt range across the sweep."""
    bounds = {b for b in (_prompt_length_bounds(run) for run in runs) if b is not None}
    return len(bounds) > 1


def build_recommendations(runs: list) -> List[str]:
    """Generate human-readable performance recommendations."""
    if not runs or has_mixed_prompt_lengths(runs):
        return []

    recs: List[str] = []
    sorted_runs = sorted(runs, key=lambda r: r.sort_key)
    rps_values = [r.summary.request_throughput for r in sorted_runs]

    if len(rps_values) >= 2:
        best_idx = rps_values.index(max(rps_values))
        if best_idx == len(rps_values) - 1:
            recs.append(
                'The system has not reached its performance bottleneck. Consider testing with higher load levels.'
            )
        elif best_idx == 0:
            recs.append('Consider lowering the load; it may be too high for the system.')
        else:
            recs.append(f'Optimal configuration appears to be around {sorted_runs[best_idx].name}.')

    last = sorted_runs[-1]
    if last.success_rate < 95:
        recs.append(
            f'Success rate at highest load ({last.name}) is '
            f'{_cell("success_rate", last.success_rate, include_unit=True)}. '
            'Check system resources or reduce the load.'
        )

    if len(sorted_runs) >= 2:
        first_lat = sorted_runs[0].summary.avg_latency
        last_lat = sorted_runs[-1].summary.avg_latency
        if first_lat > 0 and last_lat / first_lat > 3:
            recs.append(
                f'Latency grew {last_lat / first_lat:.1f}\u00d7 from lowest to highest load. '
                'The system may be under significant stress.'
            )

    return recs


def build_summary_items(
    summary,
    is_embedding_flag: bool,
) -> List[Dict[str, str]]:
    """Format *summary* fields into ``[{'key': ..., 'value': ...}]`` for the stat grid.

    Owns display-layer logic: unit conversion (ms), INF substitution, and format
    strings.
    """
    s = summary
    rate_raw = s.request_rate
    rate_str = 'INF' if rate_raw == -1 else _cell(Metrics.REQUEST_RATE, rate_raw)
    concurrency_str = 'INF' if s.concurrency == -1 else str(s.concurrency)

    base = [
        ('Total Requests', _cell(Metrics.TOTAL_REQUESTS, s.total_requests)),
        ('Succeed Requests', _cell(Metrics.SUCCEED_REQUESTS, s.succeed_requests)),
        ('Failed Requests', _cell(Metrics.FAILED_REQUESTS, s.failed_requests)),
        ('Concurrency', concurrency_str),
        ('Time Taken (s)', _cell(Metrics.TIME_TAKEN_FOR_TESTS, s.time_taken)),
        ('Request Rate (req/s)', rate_str),
        ('Request Throughput (req/s)', _cell(Metrics.REQUEST_THROUGHPUT, s.request_throughput)),
        ('Avg Latency (s)', _cell(Metrics.AVERAGE_LATENCY, s.measured_average('avg_latency'))),
    ]

    if is_embedding_flag:
        extra = [
            ('Input Tok Throughput (tok/s)', _cell(Metrics.INPUT_TOKEN_THROUGHPUT, s.input_token_throughput)),
            (
                'Avg Input Tokens',
                _cell(Metrics.AVERAGE_INPUT_TOKENS_PER_REQUEST, s.measured_average('avg_input_tokens')),
            ),
        ]
    else:
        extra = [
            ('Output Tok Throughput (tok/s)', _cell(Metrics.OUTPUT_TOKEN_THROUGHPUT, s.output_token_throughput)),
            ('Total Tok Throughput (tok/s)', _cell(Metrics.TOTAL_TOKEN_THROUGHPUT, s.total_token_throughput)),
            *(
                [
                    ('Device Count', _cell(Metrics.DEVICE_COUNT, s.device_count)),
                    (
                        'Output Throughput per Device (tok/s)',
                        _cell(Metrics.OUTPUT_TOKEN_THROUGHPUT_PER_DEVICE, s.output_token_throughput_per_device),
                    ),
                    (
                        'Total Throughput per Device (tok/s)',
                        _cell(Metrics.TOTAL_TOKEN_THROUGHPUT_PER_DEVICE, s.total_token_throughput_per_device),
                    ),
                ]
                if s.device_count is not None
                else []
            ),
            ('Avg TTFT (ms)', _cell(Metrics.AVERAGE_TIME_TO_FIRST_TOKEN, s.measured_average('avg_ttft'))),
            ('Avg TPOT (ms)', _cell(Metrics.AVERAGE_TIME_PER_OUTPUT_TOKEN, s.avg_tpot)),
            (
                'Decode (tok/s) @ Avg TPOT',
                _cell(PercentileMetrics.DECODE_THROUGHPUT, _decode_tokens_per_second(s.avg_tpot)),
            ),
            ('Avg ITL (ms)', _cell(Metrics.AVERAGE_INTER_TOKEN_LATENCY, _measured_itl(s))),
            *(
                [('Avg Steady ITL (ms)', _cell(Metrics.AVERAGE_STEADY_INTER_TOKEN_LATENCY, s.avg_steady_itl))]
                if s.avg_steady_itl is not None
                else []
            ),
            *(
                [('Avg PD Handoff Latency (ms)', _cell(Metrics.AVERAGE_PD_HANDOFF_LATENCY, s.avg_pd_handoff_latency))]
                if s.avg_pd_handoff_latency is not None
                else []
            ),
            *(
                [
                    (
                        'Avg PD Handoff Overhead (ms)',
                        _cell(Metrics.AVERAGE_PD_HANDOFF_OVERHEAD, s.avg_pd_handoff_overhead),
                    )
                ]
                if s.avg_pd_handoff_overhead is not None
                else []
            ),
            (
                'Avg Input Tokens',
                _cell(Metrics.AVERAGE_INPUT_TOKENS_PER_REQUEST, s.measured_average('avg_input_tokens')),
            ),
            (
                'Avg Output Tokens',
                _cell(Metrics.AVERAGE_OUTPUT_TOKENS_PER_REQUEST, s.measured_average('avg_output_tokens')),
            ),
        ]

    return [{'key': k, 'value': v} for k, v in base + extra]
