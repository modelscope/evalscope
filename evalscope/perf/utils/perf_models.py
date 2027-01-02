"""Pydantic v2 data models for the perf benchmark pipeline.

Provides strongly-typed, serialisable classes that replace the bare ``dict``
objects previously produced by ``db_util`` and consumed by ``rich_display``,
``generate_report``, and ``perf_charts``.

Public classes
--------------
    BenchmarkSummary   — one benchmark run's summary metrics
    PercentileRow      — a single percentile row (e.g. P99)
    PercentileResult   — the full percentile table
    RequestRecord      — a single per-request DB row
    RunData            — all data for one parallel_X_number_Y run
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator
from tabulate import tabulate

from evalscope.metrics.semantics import format_perf_value
from evalscope.perf.utils.perf_constants import Metrics, PercentileMetrics

# ---------------------------------------------------------------------------
# BenchmarkSummary
# ---------------------------------------------------------------------------


class BenchmarkSummary(BaseModel):
    """Strongly-typed snapshot of benchmark_summary.json.

    Field names use Python conventions; JSON aliases match the string constants
    in :class:`~evalscope.perf.utils.perf_constants.Metrics` so that
    ``model_dump(by_alias=True)`` produces a dict identical to the legacy
    ``BenchmarkMetrics.create_message()`` output.
    """

    model_config = ConfigDict(populate_by_name=True)

    # --- General ---
    time_taken: float = Field(0.0, alias=Metrics.TIME_TAKEN_FOR_TESTS)
    concurrency: int = Field(0, alias=Metrics.NUMBER_OF_CONCURRENCY)
    request_rate: float = Field(0.0, alias=Metrics.REQUEST_RATE)
    total_requests: int = Field(0, alias=Metrics.TOTAL_REQUESTS)
    succeed_requests: int = Field(0, alias=Metrics.SUCCEED_REQUESTS)
    failed_requests: int = Field(0, alias=Metrics.FAILED_REQUESTS)
    stream_requests: int = Field(0, alias=Metrics.STREAM_REQUESTS)
    non_stream_requests: int = Field(0, alias=Metrics.NON_STREAM_REQUESTS)
    request_throughput: float = Field(0.0, alias=Metrics.REQUEST_THROUGHPUT)
    avg_latency: float = Field(0.0, alias=Metrics.AVERAGE_LATENCY)
    avg_input_tokens: float = Field(0.0, alias=Metrics.AVERAGE_INPUT_TOKENS_PER_REQUEST)
    not_applicable_metrics: Optional[List[str]] = Field(None, alias='Not Applicable Metrics')

    # --- LLM-specific ---
    output_token_throughput: float = Field(0.0, alias=Metrics.OUTPUT_TOKEN_THROUGHPUT)
    total_token_throughput: float = Field(0.0, alias=Metrics.TOTAL_TOKEN_THROUGHPUT)
    device_count: Optional[int] = Field(None, alias=Metrics.DEVICE_COUNT)
    output_token_throughput_per_device: Optional[float] = Field(None, alias=Metrics.OUTPUT_TOKEN_THROUGHPUT_PER_DEVICE)
    total_token_throughput_per_device: Optional[float] = Field(None, alias=Metrics.TOTAL_TOKEN_THROUGHPUT_PER_DEVICE)
    avg_ttft: Optional[float] = Field(None, alias=Metrics.AVERAGE_TIME_TO_FIRST_TOKEN)
    avg_tpot: Optional[float] = Field(None, alias=Metrics.AVERAGE_TIME_PER_OUTPUT_TOKEN)
    avg_itl: Optional[float] = Field(None, alias=Metrics.AVERAGE_INTER_TOKEN_LATENCY)
    avg_steady_itl: Optional[float] = Field(None, alias=Metrics.AVERAGE_STEADY_INTER_TOKEN_LATENCY)
    avg_pd_handoff_latency: Optional[float] = Field(None, alias=Metrics.AVERAGE_PD_HANDOFF_LATENCY)
    avg_pd_handoff_overhead: Optional[float] = Field(None, alias=Metrics.AVERAGE_PD_HANDOFF_OVERHEAD)
    avg_output_tokens: float = Field(0.0, alias=Metrics.AVERAGE_OUTPUT_TOKENS_PER_REQUEST)

    # --- Input throughput (all API types) ---
    input_token_throughput: float = Field(0.0, alias=Metrics.INPUT_TOKEN_THROUGHPUT)

    # --- Multi-turn (optional) ---
    avg_turns: Optional[float] = Field(None, alias=Metrics.AVERAGE_INPUT_TURNS_PER_REQUEST)
    avg_cached_percent: Optional[float] = Field(None, alias=Metrics.AVERAGE_CACHED_PERCENT)
    cache_request_coverage_percent: Optional[float] = Field(None, alias=Metrics.CACHE_REQUEST_COVERAGE_PERCENT)
    cache_token_coverage_percent: Optional[float] = Field(None, alias=Metrics.CACHE_TOKEN_COVERAGE_PERCENT)
    avg_first_turn_ttft: Optional[float] = Field(None, alias=Metrics.AVERAGE_FIRST_TURN_TTFT)
    avg_subsequent_turn_ttft: Optional[float] = Field(None, alias=Metrics.AVERAGE_SUBSEQUENT_TURN_TTFT)

    # --- Speculative decoding (optional) ---
    avg_decoded_tokens_per_iter: Optional[float] = Field(None, alias=Metrics.AVERAGE_DECODED_TOKENS_PER_ITER)
    approx_spec_acceptance_rate: Optional[float] = Field(None, alias=Metrics.APPROX_SPECULATIVE_ACCEPTANCE_RATE)

    def measured_average(self, field: str) -> Optional[float]:
        """Read a recorded non-negative average, excluding defaults and unavailable values."""
        if field not in self.model_fields_set:
            return None
        value = getattr(self, field)
        if value is None or not math.isfinite(value) or value < 0:
            return None
        return value

    # Multi-run averaging produces fractional ints; round before validation.
    @field_validator(
        'concurrency',
        'total_requests',
        'succeed_requests',
        'failed_requests',
        'stream_requests',
        'non_stream_requests',
        mode='before',
    )
    @classmethod
    def _round_to_int(cls, v):
        if isinstance(v, float):
            return round(v)
        return v

    # -----------------------------------------------------------------------
    # Derived properties
    # -----------------------------------------------------------------------

    @property
    def success_rate(self) -> float:
        """Success rate as a percentage (0–100)."""
        if self.total_requests > 0:
            return round(self.succeed_requests / self.total_requests * 100, 1)
        return 0.0

    # -----------------------------------------------------------------------
    # Factory / serialization helpers
    # -----------------------------------------------------------------------

    @classmethod
    def from_dict(cls, d: dict) -> 'BenchmarkSummary':
        """Construct from a dict whose keys are the JSON alias strings.

        Tolerant of missing optional fields.
        """
        return cls.model_validate(d)

    def to_dict(self) -> dict:
        """Export as a dict with JSON alias keys (matches benchmark_summary.json)."""
        return self.model_dump(by_alias=True, exclude_none=True)

    def to_table(self) -> str:
        """Render summary metrics as a grouped tabulate table (simple_outline)."""

        def _fmt(field_key: str, value: float) -> str:
            return format_perf_value(value, field_key, include_unit=False)

        rows = []

        # ── General ──
        rows.append(('── General ──', ''))
        rows.append((Metrics.TIME_TAKEN_FOR_TESTS, _fmt(Metrics.TIME_TAKEN_FOR_TESTS, self.time_taken)))
        rows.append((Metrics.NUMBER_OF_CONCURRENCY, _fmt(Metrics.NUMBER_OF_CONCURRENCY, self.concurrency)))
        rows.append((Metrics.REQUEST_RATE, _fmt(Metrics.REQUEST_RATE, self.request_rate)))
        rows.append(
            ('Total / Success / Failed', f'{self.total_requests} / {self.succeed_requests} / {self.failed_requests}')
        )
        if self.stream_requests > 0 and self.non_stream_requests > 0:
            rows.append(('Stream / Non-Stream', f'{self.stream_requests} / {self.non_stream_requests}'))
        rows.append((Metrics.REQUEST_THROUGHPUT, _fmt(Metrics.REQUEST_THROUGHPUT, self.request_throughput)))

        # ── Latency ──
        rows.append(('── Latency ──', ''))
        rows.append((Metrics.AVERAGE_LATENCY, _fmt(Metrics.AVERAGE_LATENCY, self.avg_latency)))
        if self.avg_ttft:
            rows.append((Metrics.AVERAGE_TIME_TO_FIRST_TOKEN, _fmt(Metrics.AVERAGE_TIME_TO_FIRST_TOKEN, self.avg_ttft)))
        if self.avg_tpot is not None:
            rows.append(
                (Metrics.AVERAGE_TIME_PER_OUTPUT_TOKEN, _fmt(Metrics.AVERAGE_TIME_PER_OUTPUT_TOKEN, self.avg_tpot))
            )
        if self.avg_itl:
            rows.append((Metrics.AVERAGE_INTER_TOKEN_LATENCY, _fmt(Metrics.AVERAGE_INTER_TOKEN_LATENCY, self.avg_itl)))
        if self.avg_steady_itl is not None:
            rows.append(
                (
                    Metrics.AVERAGE_STEADY_INTER_TOKEN_LATENCY,
                    _fmt(Metrics.AVERAGE_STEADY_INTER_TOKEN_LATENCY, self.avg_steady_itl),
                )
            )
        if self.avg_pd_handoff_latency is not None:
            rows.append(
                (
                    Metrics.AVERAGE_PD_HANDOFF_LATENCY,
                    _fmt(Metrics.AVERAGE_PD_HANDOFF_LATENCY, self.avg_pd_handoff_latency),
                )
            )
        if self.avg_pd_handoff_overhead is not None:
            rows.append(
                (
                    Metrics.AVERAGE_PD_HANDOFF_OVERHEAD,
                    _fmt(Metrics.AVERAGE_PD_HANDOFF_OVERHEAD, self.avg_pd_handoff_overhead),
                )
            )

        # ── Tokens ──
        rows.append(('── Tokens ──', ''))
        rows.append(
            (
                Metrics.AVERAGE_INPUT_TOKENS_PER_REQUEST,
                _fmt(Metrics.AVERAGE_INPUT_TOKENS_PER_REQUEST, self.avg_input_tokens),
            )
        )
        if self.avg_output_tokens:
            rows.append(
                (
                    Metrics.AVERAGE_OUTPUT_TOKENS_PER_REQUEST,
                    _fmt(Metrics.AVERAGE_OUTPUT_TOKENS_PER_REQUEST, self.avg_output_tokens),
                )
            )
        if self.output_token_throughput:
            rows.append(
                (Metrics.OUTPUT_TOKEN_THROUGHPUT, _fmt(Metrics.OUTPUT_TOKEN_THROUGHPUT, self.output_token_throughput))
            )
        if self.total_token_throughput:
            rows.append(
                (Metrics.TOTAL_TOKEN_THROUGHPUT, _fmt(Metrics.TOTAL_TOKEN_THROUGHPUT, self.total_token_throughput))
            )
        if self.device_count is not None:
            rows.append((Metrics.DEVICE_COUNT, _fmt(Metrics.DEVICE_COUNT, self.device_count)))
            if self.output_token_throughput_per_device is not None:
                rows.append(
                    (
                        Metrics.OUTPUT_TOKEN_THROUGHPUT_PER_DEVICE,
                        _fmt(Metrics.OUTPUT_TOKEN_THROUGHPUT_PER_DEVICE, self.output_token_throughput_per_device),
                    )
                )
            if self.total_token_throughput_per_device is not None:
                rows.append(
                    (
                        Metrics.TOTAL_TOKEN_THROUGHPUT_PER_DEVICE,
                        _fmt(Metrics.TOTAL_TOKEN_THROUGHPUT_PER_DEVICE, self.total_token_throughput_per_device),
                    )
                )
        if self.input_token_throughput:
            rows.append(
                (Metrics.INPUT_TOKEN_THROUGHPUT, _fmt(Metrics.INPUT_TOKEN_THROUGHPUT, self.input_token_throughput))
            )

        # ── Multi-turn (optional) ──
        multiturn_present = any(
            v is not None
            for v in (
                self.avg_turns,
                self.avg_cached_percent,
                self.avg_first_turn_ttft,
                self.avg_subsequent_turn_ttft,
            )
        )
        if multiturn_present:
            rows.append(('── Multi-turn ──', ''))
            if self.avg_turns is not None:
                rows.append(
                    (
                        Metrics.AVERAGE_INPUT_TURNS_PER_REQUEST,
                        _fmt(Metrics.AVERAGE_INPUT_TURNS_PER_REQUEST, self.avg_turns),
                    )
                )
            if self.avg_cached_percent is not None:
                rows.append(
                    (Metrics.AVERAGE_CACHED_PERCENT, _fmt(Metrics.AVERAGE_CACHED_PERCENT, self.avg_cached_percent))
                )
            if self.cache_request_coverage_percent is not None:
                rows.append(
                    (
                        Metrics.CACHE_REQUEST_COVERAGE_PERCENT,
                        _fmt(Metrics.CACHE_REQUEST_COVERAGE_PERCENT, self.cache_request_coverage_percent),
                    )
                )
            if self.cache_token_coverage_percent is not None:
                rows.append(
                    (
                        Metrics.CACHE_TOKEN_COVERAGE_PERCENT,
                        _fmt(Metrics.CACHE_TOKEN_COVERAGE_PERCENT, self.cache_token_coverage_percent),
                    )
                )
            if self.avg_first_turn_ttft is not None:
                rows.append(
                    (Metrics.AVERAGE_FIRST_TURN_TTFT, _fmt(Metrics.AVERAGE_FIRST_TURN_TTFT, self.avg_first_turn_ttft))
                )
            if self.avg_subsequent_turn_ttft is not None:
                rows.append(
                    (
                        Metrics.AVERAGE_SUBSEQUENT_TURN_TTFT,
                        _fmt(Metrics.AVERAGE_SUBSEQUENT_TURN_TTFT, self.avg_subsequent_turn_ttft),
                    )
                )

        # ── Speculative Decoding (optional) ──
        if self.avg_decoded_tokens_per_iter is not None or self.approx_spec_acceptance_rate is not None:
            rows.append(('── Speculative Decoding ──', ''))
            if self.avg_decoded_tokens_per_iter is not None:
                rows.append(
                    (
                        Metrics.AVERAGE_DECODED_TOKENS_PER_ITER,
                        _fmt(Metrics.AVERAGE_DECODED_TOKENS_PER_ITER, self.avg_decoded_tokens_per_iter),
                    )
                )
            if self.approx_spec_acceptance_rate is not None:
                rows.append(
                    (
                        Metrics.APPROX_SPECULATIVE_ACCEPTANCE_RATE,
                        _fmt(Metrics.APPROX_SPECULATIVE_ACCEPTANCE_RATE, self.approx_spec_acceptance_rate),
                    )
                )

        raw = tabulate(rows, headers=['Metric', 'Value'], tablefmt='simple_outline', colalign=('left', 'right'))

        return raw


# ---------------------------------------------------------------------------
# PercentileRow / PercentileResult
# ---------------------------------------------------------------------------


class PercentileRow(BaseModel):
    """A single percentile point row (e.g. P50, P99) from benchmark_percentile.json."""

    model_config = ConfigDict(populate_by_name=True)

    percentile: str = Field('', alias=PercentileMetrics.PERCENTILES)
    latency: Optional[float] = Field(None, alias=PercentileMetrics.LATENCY)
    ttft: Optional[float] = Field(None, alias=PercentileMetrics.TTFT)
    itl: Optional[float] = Field(None, alias=PercentileMetrics.ITL)
    steady_itl: Optional[float] = Field(None, alias=PercentileMetrics.STEADY_ITL)
    pd_handoff_latency: Optional[float] = Field(None, alias=PercentileMetrics.PD_HANDOFF_LATENCY)
    pd_handoff_overhead: Optional[float] = Field(None, alias=PercentileMetrics.PD_HANDOFF_OVERHEAD)
    tpot: Optional[float] = Field(None, alias=PercentileMetrics.TPOT)
    input_tokens: Optional[float] = Field(None, alias=PercentileMetrics.INPUT_TOKENS)
    output_tokens: Optional[float] = Field(None, alias=PercentileMetrics.OUTPUT_TOKENS)
    output_throughput: Optional[float] = Field(None, alias=PercentileMetrics.OUTPUT_THROUGHPUT)
    input_throughput: Optional[float] = Field(None, alias=PercentileMetrics.INPUT_THROUGHPUT)
    total_throughput: Optional[float] = Field(None, alias=PercentileMetrics.TOTAL_THROUGHPUT)
    decode_throughput: Optional[float] = Field(None, alias=PercentileMetrics.DECODE_THROUGHPUT)

    @classmethod
    def from_dict(cls, d: dict) -> 'PercentileRow':
        """Construct from a dict whose keys are alias strings."""
        return cls.model_validate(d)

    def to_dict(self) -> dict:
        """Export as alias-keyed dict (matches one row of benchmark_percentile.json)."""
        return self.model_dump(by_alias=True, exclude_none=True)


class PercentileResult(BaseModel):
    """The full percentile table, stored as an ordered list of :class:`PercentileRow`."""

    rows: List[PercentileRow] = Field(default_factory=list)

    # -----------------------------------------------------------------------
    # Factory methods
    # -----------------------------------------------------------------------

    @classmethod
    def average(cls, results: List[PercentileResult]) -> PercentileResult:
        """Average matching percentile labels across responding repeats.

        A missing measurement in any repeat leaves that percentile unmeasured.
        Preserve the first table's order even when archives use different row orders.
        """
        if not results:
            return cls()
        tables = [{row.percentile: row for row in result.rows} for result in results]
        rows = []
        for label in tables[0]:
            if not all(label in table for table in tables):
                continue
            means = {}
            for field in PercentileRow.model_fields:
                if field == 'percentile':
                    continue
                values = [getattr(table[label], field) for table in tables]
                if all(value is not None and math.isfinite(value) for value in values):
                    means[field] = sum(values) / len(values)
            rows.append(PercentileRow(percentile=label, **means))
        return cls(rows=rows)

    @classmethod
    def from_transposed(cls, d: dict) -> 'PercentileResult':
        """Construct from the *transposed* dict produced by ``get_percentile_results``.

        Input format::

            {
                'Percentiles': ['10%', '25%', ..., '99%'],
                'Latency (s)': [0.1, 0.2, ..., 0.9],
                'TTFT (s)':    [0.05, ...],
                ...
            }
        """
        if not d:
            return cls(rows=[])
        percentile_labels: List[str] = d.get(PercentileMetrics.PERCENTILES, [])
        n = len(percentile_labels)
        rows = []
        for i in range(n):
            row_dict: Dict[str, Any] = {PercentileMetrics.PERCENTILES: percentile_labels[i]}
            for key, values in d.items():
                if key == PercentileMetrics.PERCENTILES:
                    continue
                if isinstance(values, list) and i < len(values):
                    row_dict[key] = values[i]
            rows.append(PercentileRow.from_dict(row_dict))
        return cls(rows=rows)

    @classmethod
    def from_list(cls, rows_list: List[dict]) -> 'PercentileResult':
        """Construct from a list of row dicts (the stored benchmark_percentile.json format)."""
        if not rows_list:
            return cls(rows=[])
        return cls(rows=[PercentileRow.from_dict(r) for r in rows_list])

    # -----------------------------------------------------------------------
    # Query helpers
    # -----------------------------------------------------------------------

    def get_p(self, percentile_str: str, metric_field: str) -> float:
        """Return the value for *metric_field* at *percentile_str* (e.g. ``'99%'``).

        *metric_field* is the **Python attribute name** on :class:`PercentileRow`
        (e.g. ``'latency'``, ``'ttft'``, ``'tpot'``).
        Returns ``0.0`` if not found.
        """
        for row in self.rows:
            if row.percentile == percentile_str:
                return float(getattr(row, metric_field) or 0)
        return 0.0

    def get_p99(self, metric_field: str) -> float:
        """Return the P99 value for *metric_field*. Convenience wrapper."""
        return self.get_p('99%', metric_field)

    def get_p_by_alias(self, percentile_str: str, alias: str) -> float:
        """Return value by *alias* (the JSON key string) at *percentile_str*.

        Used by legacy code paths that still operate on alias strings.
        Returns ``0.0`` if not found.
        """
        # Build alias -> field name mapping once at call time
        alias_map = {
            field_info.alias: name for name, field_info in PercentileRow.model_fields.items() if field_info.alias
        }
        field_name = alias_map.get(alias)
        if field_name is None:
            return 0.0
        return self.get_p(percentile_str, field_name)

    def get_p99_by_alias(self, alias: str) -> float:
        """Return P99 value by alias string. Convenience wrapper."""
        return self.get_p_by_alias('99%', alias)

    # -----------------------------------------------------------------------
    # Serialization helpers
    # -----------------------------------------------------------------------

    def to_columns(self) -> dict:
        """Export as a transposed column dict (matches get_percentile_results output).

        Used by db_util for tabulate display and JSON writing.
        """
        if not self.rows:
            return {}
        result: Dict[str, list] = {PercentileMetrics.PERCENTILES: [r.percentile for r in self.rows]}
        for name, field_info in PercentileRow.model_fields.items():
            alias = field_info.alias
            if alias == PercentileMetrics.PERCENTILES or alias is None:
                continue
            values = [getattr(row, name) for row in self.rows]
            if any(v is not None for v in values):
                result[alias] = [v if v is not None else float('nan') for v in values]
        return result

    def to_list(self) -> List[dict]:
        """Export as a list of alias-keyed row dicts (for benchmark_percentile.json)."""
        return [r.to_dict() for r in self.rows]

    def to_table(self) -> str:
        """Render percentile results as a formatted table string.

        Rows are metrics, columns are percentile labels (e.g. 5%, 10%, ..., 99%).
        Numeric values use the semantics declared for their metric key.
        """
        col_data = self.to_columns()
        p_labels = col_data.get(PercentileMetrics.PERCENTILES, [])
        rows = [
            [metric]
            + [format_perf_value(v, metric, include_unit=False) if isinstance(v, (int, float)) else v for v in values]
            for metric, values in col_data.items()
            if metric != PercentileMetrics.PERCENTILES
        ]
        col_align = ('left',) + ('right',) * len(p_labels)
        return tabulate(
            rows,
            headers=['Metric'] + p_labels,
            tablefmt='simple_outline',
            disable_numparse=True,
            colalign=col_align,
        )


# ---------------------------------------------------------------------------
# RequestRecord
# ---------------------------------------------------------------------------


_LENGTH_REASONS = frozenset(('length', 'max_tokens', 'max_output_tokens'))
_TERMINAL_REASONS = frozenset(('stop', 'end_turn', 'tool_calls', 'content_filter', 'tool_use'))
_MAX_SQLITE_INT = 1 << 63


def response_details(messages: object) -> dict[str, str | int]:
    """Read reported counts and finish reasons, which may arrive in separate stream chunks."""
    finish_reason: Optional[str] = None
    reasoning_tokens: Optional[int] = None
    text_tokens: Optional[int] = None
    length_reasons = _LENGTH_REASONS
    terminal_reasons = _TERMINAL_REASONS
    max_int = _MAX_SQLITE_INT

    for message in messages if type(messages) is list else (messages,):
        if type(message) is not dict and not isinstance(message, dict):
            continue

        if 'response' in message:
            wrapped = message['response']
            if not wrapped:
                response = message
            elif type(wrapped) is dict or isinstance(wrapped, dict):
                response = wrapped
            else:
                continue
        else:
            response = message

        if 'usage' in response:
            usage = response['usage']
            if type(usage) is dict or isinstance(usage, dict):
                tokens = usage.get('completion_tokens_details') or usage.get('output_tokens_details')
                if type(tokens) is dict or isinstance(tokens, dict):
                    rt = tokens.get('reasoning_tokens')
                    if type(rt) is int and 0 <= rt < max_int:
                        reasoning_tokens = rt
                    tt = tokens.get('text_tokens')
                    if type(tt) is int and 0 <= tt < max_int:
                        text_tokens = tt

        reason = None
        if 'incomplete_details' in response:
            incomplete = response['incomplete_details']
            if type(incomplete) is dict or isinstance(incomplete, dict):
                reason = incomplete.get('reason')
            elif 'stop_reason' in response:
                reason = response['stop_reason']
        elif 'stop_reason' in response:
            reason = response['stop_reason']

        if 'type' in response and response['type'] == 'message_delta':
            delta = response.get('delta')
            if type(delta) is dict or isinstance(delta, dict):
                reason = delta.get('stop_reason')

        choices = response.get('choices')
        if reason is None and not choices:
            continue

        if reason is not None:
            if reason in length_reasons:
                finish_reason = 'length'
            elif finish_reason is None and reason in terminal_reasons:
                finish_reason = reason

        if choices and (type(choices) is list or isinstance(choices, list)):
            for choice in choices:
                if type(choice) is not dict and not isinstance(choice, dict):
                    continue
                choice_reason = choice.get('finish_reason')
                if choice_reason is None:
                    continue
                if choice_reason in length_reasons:
                    finish_reason = 'length'
                elif finish_reason is None and choice_reason in terminal_reasons:
                    finish_reason = choice_reason

    details: dict[str, str | int] = {}
    if finish_reason is not None:
        details['finish_reason'] = finish_reason
    if reasoning_tokens is not None:
        details['reasoning_tokens'] = reasoning_tokens
    if text_tokens is not None:
        details['text_tokens'] = text_tokens
    return details


class RequestRecord(BaseModel):
    """A single benchmark request record loaded from the SQLite DB."""

    start_time: float = 0.0
    completed_time: float = 0.0
    latency: float = 0.0
    first_chunk_latency: Optional[float] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    inter_token_latencies: List[float] = Field(default_factory=list)
    time_per_output_token: Optional[float] = None
    success: bool = False
    finish_reason: Optional[str] = None
    reasoning_tokens: Optional[int] = None
    text_tokens: Optional[int] = None


# ---------------------------------------------------------------------------
# RunData
# ---------------------------------------------------------------------------


class RunData(BaseModel):
    """All data for a single benchmark run (one parallel_X_number_Y directory).

    Two run modes are supported:

    * **closed-loop** (``parallel_<N>_number_<M>``): ``parallel`` holds the
      real concurrency value; ``rate`` is ``None``.
    * **open-loop** (``rate_<R>_number_<M>``): ``parallel`` is set to ``0``
      (placeholder – no fixed concurrency); ``rate`` holds the real request
      rate in req/s.

    Use :attr:`sort_key` instead of ``parallel`` whenever you need a
    meaningful ordering that works correctly for both modes.
    """

    dir_name: str
    parallel: int
    number: int
    summary: BenchmarkSummary
    percentiles: PercentileResult
    args: Dict[str, Any] = Field(default_factory=dict)
    requests: List[RequestRecord] = Field(default_factory=list)
    # open-loop mode: the target request rate (req/s); None for closed-loop.
    rate: Optional[float] = Field(default=None)
    # SLA probes folded into this point. 1 for an ordinary sweep directory.
    repeats: int = 1
    # None unless this point aggregates SLA repeats. False when any repeat missed a request.
    request_gate_passed: Optional[bool] = None
    # Probe directories included in an aggregated SLA point, relative to the output directory.
    source_dirs: List[str] = Field(default_factory=list)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # -----------------------------------------------------------------------
    # Derived properties
    # -----------------------------------------------------------------------

    @property
    def is_open_loop(self) -> bool:
        """Return ``True`` when this run used open-loop (rate) mode."""
        return self.rate is not None

    @property
    def sort_key(self) -> float:
        """Comparable key for ordering runs within a sweep.

        * open-loop  → real request rate (req/s) as a float
        * closed-loop → concurrency (``parallel``) cast to float

        Using this instead of ``parallel`` avoids the old ``rate * 1000``
        integer hack and guarantees correct ordering for both modes.
        """
        if self.is_open_loop:
            return float(self.rate)  # type: ignore[arg-type]
        return float(self.parallel)

    @property
    def name(self) -> str:
        """Human-readable run label.

        * closed-loop (``parallel_<N>_number_<M>``) → "Parallel N / Number M"
        * open-loop with a fixed rate               → "Rate R rps / Number M"
        * open-loop with no fixed rate (rate=-1)    → "Open-loop / Number M"

        An aggregated SLA pressure appends ``N repeats / request gate passed|failed``.
        """
        if not self.is_open_loop:
            label = f'Parallel {self.parallel} / Number {self.number}'
        elif self.rate is not None and self.rate < 0:
            label = f'Open-loop / Number {self.number}'
        else:
            label = f'Rate {self.rate} rps / Number {self.number}'
        if self.repeats <= 1 or self.request_gate_passed is None:
            return label
        verdict = 'passed' if self.request_gate_passed else 'failed'
        return f'{label} · {self.repeats} repeats / request gate {verdict}'

    @property
    def success_rate(self) -> float:
        """Success rate delegated to BenchmarkSummary."""
        return self.summary.success_rate

    def get_p99(self, metric_field: str) -> float:
        """P99 lookup delegated to PercentileResult.

        *metric_field* may be either a Python attribute name (e.g. ``'latency'``)
        or a JSON alias string (e.g. ``'Latency (s)'``).
        """
        # Check if it looks like an alias (contains spaces / parentheses)
        if ' ' in metric_field or '(' in metric_field:
            return self.percentiles.get_p99_by_alias(metric_field)
        return self.percentiles.get_p99(metric_field)

    # -----------------------------------------------------------------------
    # JSON helper for serializing whole RunData (optional convenience)
    # -----------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Export the run summary and percentiles as plain dicts."""
        return {
            'dir_name': self.dir_name,
            'parallel': self.parallel,
            'number': self.number,
            'summary': self.summary.to_dict(),
            'percentiles': self.percentiles.to_list(),
            'args': self.args,
        }
