"""Per-trace metrics aggregator for multi-turn benchmarks.

In multi-turn / trace-replay workloads each conversation (one ``trace_id``)
contains multiple sequential turns.  Single-request metrics
(:class:`~evalscope.perf.utils.benchmark_util.MetricsAccumulator`) treat every
turn as an independent sample, which conflates cold prefill (turn 1) with
warm prefix-cache hits (turn N) and hides genuinely trace-shaped quantities
such as time-to-final-answer-token (TTFAT) and eligible cache hit rate.

This module provides:

* :class:`TraceAccumulator` - feed it ``BenchmarkData`` items keyed by
  ``trace_id`` and it builds per-trace turn lists.  Single-turn benchmarks
  (``trace_id is None``) contribute nothing.
* :class:`TraceLevelSummary` - immutable Pydantic snapshot with one row per
  trace-level metric and percentile columns matching the upstream ``trie``
  reporting format (mean / min / p50 / p90 / p95 / p99 / max).

Metric definitions (per trace):

* ``Latency (s)``: ``last_turn.completed_time - first_turn.start_time``.
* ``First-Turn TTFT (s)``: TTFT of the first turn (cold prefill).
* ``TTFAT (s)``: ``last_turn.start_time + last_turn.ttft - first_turn.start_time``
  - end-to-end wall-clock from trace start to the first token of the final
  assistant reply.
* ``Decode TPS``: arithmetic mean over turns of
  ``(completion_tokens - 1) / (latency - ttft)`` for turns with
  ``completion_tokens > 1`` and ``latency > ttft``.  Matches ``trie``'s
  per-trace aggregation. Traces without a measurable decode interval
  are excluded from this metric.
* ``Cache Hit Rate (%)``: ``sum(cached_tokens) / sum(prompt_tokens)`` over
  turns whose server reported ``cached_tokens``.
* ``Eligible Cache Hit Rate (%)``: ``sum(cached_tokens) / sum(eligible)``
  where ``eligible_i = prev_prompt_tokens + prev_completion_tokens``
  (turn 1 contributes 0 to both numerator and denominator), over the same
  reported turns.  Reflects the fraction of theoretically-cacheable tokens
  the server actually reused.

As in :class:`~evalscope.perf.utils.benchmark_util.MetricsAccumulator`, a turn
without a reported ``cached_tokens`` is unknown, not a miss.  A trace with no
reported turn has no cache rate, and the two cache rows are omitted when no
trace has one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from tabulate import tabulate

from evalscope.metrics.semantics import format_perf_value

if TYPE_CHECKING:
    from evalscope.perf.utils.benchmark_util import BenchmarkData

# ---------------------------------------------------------------------------
# Internal per-trace state
# ---------------------------------------------------------------------------


@dataclass
class _TraceTurn:
    """Single turn within one trace, holding fields needed for derivation."""

    start_time: float
    completed_time: float
    ttft: Optional[float]
    latency: float
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: Optional[int]
    eligible_prompt_tokens: int


@dataclass
class _TraceState:
    trace_id: str
    turns: List[_TraceTurn] = field(default_factory=list)
    completed: bool = False

    # --- Derived per-trace metrics --------------------------------------
    @property
    def latency(self) -> float:
        if not self.turns:
            return 0.0
        return max(self.turns[-1].completed_time - self.turns[0].start_time, 0.0)

    @property
    def first_turn_ttft(self) -> Optional[float]:
        return self.turns[0].ttft if self.turns else None

    @property
    def ttfat(self) -> Optional[float]:
        if not self.turns:
            return None
        last = self.turns[-1]
        if last.ttft is None:
            return None
        first = self.turns[0]
        return max((last.start_time + last.ttft) - first.start_time, 0.0)

    @property
    def decode_tps(self) -> Optional[float]:
        samples: List[float] = []
        for t in self.turns:
            if t.ttft is not None and t.completion_tokens > 1 and t.latency > t.ttft:
                samples.append((t.completion_tokens - 1) / (t.latency - t.ttft))
        if not samples:
            return None
        return sum(samples) / len(samples)

    @property
    def _cache_reported_turns(self) -> List[_TraceTurn]:
        return [t for t in self.turns if t.cached_tokens is not None]

    @property
    def cache_hit_rate(self) -> Optional[float]:
        reported = self._cache_reported_turns
        if not reported:
            return None
        total_prompt = sum(t.prompt_tokens for t in reported)
        if total_prompt <= 0:
            return 0.0
        total_cached = sum(t.cached_tokens for t in reported)
        return total_cached / total_prompt * 100.0

    @property
    def eligible_cache_hit_rate(self) -> Optional[float]:
        reported = self._cache_reported_turns
        if not reported:
            return None
        eligible_turns = [t for t in reported if t.eligible_prompt_tokens > 0]
        if not eligible_turns:
            return 0.0
        total_eligible = sum(t.eligible_prompt_tokens for t in eligible_turns)
        total_cached = sum(t.cached_tokens for t in eligible_turns)
        if total_eligible <= 0:
            return 0.0
        return total_cached / total_eligible * 100.0


# ---------------------------------------------------------------------------
# Public accumulator
# ---------------------------------------------------------------------------


@dataclass
class TraceAccumulator:
    """Builds per-trace turn lists by feeding completed ``BenchmarkData`` items.

    Use :meth:`feed` once per item and :meth:`to_summary` at the end of the run
    to obtain an immutable :class:`TraceLevelSummary` of successfully finished
    conversations.  Warmup and single-turn items are ignored. A failed turn
    discards its conversation's successful prefix.
    """

    _traces: Dict[str, _TraceState] = field(default_factory=dict)

    def feed(self, data: 'BenchmarkData') -> None:
        if data.is_warmup or data.trace_id is None:
            return
        if not data.success:
            self._traces.pop(data.trace_id, None)
            return

        state = self._traces.setdefault(data.trace_id, _TraceState(trace_id=data.trace_id))
        if state.turns:
            prev = state.turns[-1]
            eligible = (prev.prompt_tokens or 0) + (prev.completion_tokens or 0)
        else:
            eligible = 0
        state.turns.append(
            _TraceTurn(
                start_time=data.start_time,
                completed_time=data.completed_time,
                ttft=data.first_chunk_latency,
                latency=data.query_latency,
                prompt_tokens=data.prompt_tokens or 0,
                completion_tokens=data.completion_tokens or 0,
                cached_tokens=data.cached_tokens,
                eligible_prompt_tokens=eligible,
            )
        )
        state.completed = data.is_last_turn

    @property
    def n_traces(self) -> int:
        return sum(state.completed for state in self._traces.values())

    def to_summary(self) -> 'TraceLevelSummary':
        traces = [state for state in self._traces.values() if state.completed]
        if not traces:
            return TraceLevelSummary(n_traces=0, rows=[])

        # Per-metric value vectors (one entry per trace).
        per_metric: List[tuple] = [
            ('Latency (s)', [t.latency for t in traces]),
            ('First-Turn TTFT (s)', [t.first_turn_ttft for t in traces]),
            ('TTFAT (s)', [t.ttfat for t in traces]),
            ('Decode TPS', [t.decode_tps for t in traces]),
            ('Cache Hit Rate (%)', [t.cache_hit_rate for t in traces]),
            ('Eligible Cache Hit Rate (%)', [t.eligible_cache_hit_rate for t in traces]),
        ]

        # Each metric uses only the traces that have a measurement for it.
        rows = []
        for name, values in per_metric:
            known = [value for value in values if value is not None]
            if known:
                rows.append(TraceMetricStats.from_values(name, known))
        return TraceLevelSummary(n_traces=len(traces), rows=rows)


# ---------------------------------------------------------------------------
# Pydantic snapshot models
# ---------------------------------------------------------------------------


class TraceMetricStats(BaseModel):
    """Aggregate stats for one trace-level metric across all traces.

    Percentile labels match the upstream ``trie`` per-trace report
    (mean/min/p50/p90/p95/p99/max).
    """

    model_config = ConfigDict(populate_by_name=True)

    metric: str
    mean: float = 0.0
    min: float = 0.0
    p50: float = 0.0
    p90: float = 0.0
    p95: float = 0.0
    p99: float = 0.0
    max: float = 0.0

    @classmethod
    def from_values(cls, metric: str, values: List[float]) -> 'TraceMetricStats':
        if not values:
            return cls(metric=metric)
        arr = np.asarray(values, dtype=float)
        return cls(
            metric=metric,
            mean=float(arr.mean()),
            min=float(arr.min()),
            p50=float(np.percentile(arr, 50)),
            p90=float(np.percentile(arr, 90)),
            p95=float(np.percentile(arr, 95)),
            p99=float(np.percentile(arr, 99)),
            max=float(arr.max()),
        )


class TraceLevelSummary(BaseModel):
    """Per-trace summary table with one row per metric, columns per statistic."""

    n_traces: int = 0
    rows: List[TraceMetricStats] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return self.n_traces == 0 or not self.rows

    def to_dict(self) -> dict:
        return {'n_traces': self.n_traces, 'rows': [r.model_dump() for r in self.rows]}

    def to_table(self) -> str:
        if self.is_empty():
            return ''
        headers = ['Metric', 'mean', 'min', 'p50', 'p90', 'p95', 'p99', 'max']
        body = [
            [
                r.metric,
                format_perf_value(r.mean, r.metric, include_unit=False),
                format_perf_value(r.min, r.metric, include_unit=False),
                format_perf_value(r.p50, r.metric, include_unit=False),
                format_perf_value(r.p90, r.metric, include_unit=False),
                format_perf_value(r.p95, r.metric, include_unit=False),
                format_perf_value(r.p99, r.metric, include_unit=False),
                format_perf_value(r.max, r.metric, include_unit=False),
            ]
            for r in self.rows
        ]
        col_align = ('left',) + ('right',) * 7
        return tabulate(
            body,
            headers=headers,
            tablefmt='simple_outline',
            disable_numparse=True,
            colalign=col_align,
        )
