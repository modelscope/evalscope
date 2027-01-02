# Copyright (c) Alibaba, Inc. and its affiliates.
"""Thread-safe performance metrics collector for the evaluation pipeline.

PerfCollector is instantiated by DefaultEvaluator at startup.  It accumulates
per-**request** PerformanceMetrics objects produced during model inference and
exposes summary statistics and JSON export helpers.

Each ``record`` call represents a single generation request. For single-turn
benchmarks this is 1-to-1 with a sample; for multi-turn benchmarks a sample
produces one record per assistant turn, tagged with ``(sample_index,
turn_index)`` so downstream consumers can inspect / filter per-turn or
per-sample breakdowns while aggregate statistics are always computed at the
request granularity.
"""

import math
import operator
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from evalscope.api.messages.perf_metrics import PerformanceMetrics, PerfSummary
from evalscope.utils.function_utils import thread_safe
from evalscope.utils.logger import get_logger

logger = get_logger()

_PERCENTILES: Tuple[float, ...] = (0.25, 0.5, 0.75, 0.9, 0.99)
_PERCENTILE_KEYS: Tuple[str, ...] = ('25%', '50%', '75%', '90%', '99%')
_STAT_KEYS: Tuple[str, ...] = ('mean', 'std', 'min', '25%', '50%', '75%', '90%', '99%', 'max')
_NONE_STATS: Dict[str, Optional[float]] = {k: None for k in _STAT_KEYS}
_PARTITION_MIN_SIZE = 256
_MAX_HIST_RANGE = 131_072

_GET_PERF = operator.attrgetter('perf')
_GET_LATENCY = operator.attrgetter('latency')
_GET_TTFT = operator.attrgetter('ttft')
_GET_INPUT_TOKENS = operator.attrgetter('input_tokens')
_GET_OUTPUT_TOKENS = operator.attrgetter('output_tokens')


@dataclass
class _PerfRecord:
    """Internal container pairing a PerformanceMetrics with its identity."""

    perf: PerformanceMetrics
    sample_index: Optional[Any] = None
    turn_index: Optional[int] = None


def _array_stats(buf: np.ndarray, *, destroy: bool = True) -> Tuple[dict, float, float]:
    """Compute summary statistics numerically identical to ``pd.Series.describe``.

    Returns ``(stats_dict, mean, total)`` where ``stats_dict`` has keys:
    ``mean / std / min / 25% / 50% / 75% / 90% / 99% / max``, all rounded to
    6 decimal places. ``std`` uses ``ddof=1``; NaN values (e.g. ``std`` when
    only a single sample exists) are mapped to ``None`` for strict JSON output.

    When ``destroy`` is True, ``buf`` may be partitioned or sorted in place to
    avoid allocating an extra copy.
    """
    n = buf.size
    if n == 0:
        return _NONE_STATS.copy(), 0.0, 0.0

    if np.isnan(buf).any():
        buf = buf[~np.isnan(buf)]
        n = buf.size
        if n == 0:
            return _NONE_STATS.copy(), 0.0, 0.0

    total = float(buf.sum())
    mean = total / n
    if n == 1:
        val = round(mean, 6)
        return (
            {
                'mean': val,
                'std': None,
                'min': val,
                '25%': val,
                '50%': val,
                '75%': val,
                '90%': val,
                '99%': val,
                'max': val,
            },
            mean,
            total,
        )

    std_val = float(buf.std(ddof=1))
    nm1 = n - 1
    if not destroy:
        buf = buf.copy()

    if n >= _PARTITION_MIN_SIZE:
        lo_hi: List[Tuple[int, int]] = []
        fracs: List[float] = []
        kth_set = {0, nm1}
        for p in _PERCENTILES:
            idx_f = p * nm1
            lo = int(idx_f)
            hi = lo if idx_f == lo else lo + 1
            kth_set.add(lo)
            kth_set.add(hi)
            lo_hi.append((lo, hi))
            fracs.append(idx_f - lo)
        buf.partition(sorted(kth_set))
    else:
        buf.sort()
        lo_hi = []
        fracs = []
        for p in _PERCENTILES:
            idx_f = p * nm1
            lo = int(idx_f)
            hi = lo if idx_f == lo else lo + 1
            lo_hi.append((lo, hi))
            fracs.append(idx_f - lo)

    out: dict = {
        'mean': round(mean, 6),
        'std': None if math.isnan(std_val) else round(std_val, 6),
        'min': round(float(buf[0]), 6),
        'max': round(float(buf[nm1]), 6),
    }
    for key, (lo, hi), frac in zip(_PERCENTILE_KEYS, lo_hi, fracs):
        v_lo = float(buf[lo])
        qv = v_lo if frac == 0.0 else v_lo + frac * (float(buf[hi]) - v_lo)
        out[key] = None if math.isnan(qv) else round(qv, 6)
    return out, mean, total


def _int_array_stats(buf: np.ndarray) -> Tuple[dict, float, int]:
    """Compute exact summary statistics over bounded non-negative integers via histogram CDF."""
    n = buf.size
    vmin = int(buf.min())
    vmax = int(buf.max())
    total_int = int(buf.sum(dtype=np.int64))
    mean = total_int / n
    if n == 1:
        val = round(mean, 6)
        return (
            {
                'mean': val,
                'std': None,
                'min': val,
                '25%': val,
                '50%': val,
                '75%': val,
                '90%': val,
                '99%': val,
                'max': val,
            },
            mean,
            total_int,
        )

    std_val = float(buf.std(ddof=1))
    cdf = np.cumsum(np.bincount(buf))
    nm1 = n - 1
    out: dict = {
        'mean': round(mean, 6),
        'std': None if math.isnan(std_val) else round(std_val, 6),
        'min': round(float(vmin), 6),
        'max': round(float(vmax), 6),
    }
    for key, p in zip(_PERCENTILE_KEYS, _PERCENTILES):
        idx_f = p * nm1
        lo = int(idx_f)
        v_lo = int(np.searchsorted(cdf, lo + 1, side='left'))
        frac = idx_f - lo
        if frac == 0.0:
            qv = float(v_lo)
        else:
            v_hi = int(np.searchsorted(cdf, lo + 2, side='left'))
            qv = v_lo + frac * (v_hi - v_lo)
        out[key] = round(qv, 6)
    return out, mean, total_int


def _compute_streaming_stats(
    lat_buf: np.ndarray,
    ttft_buf: np.ndarray,
    out_buf: np.ndarray,
) -> Tuple[Optional[dict], Optional[dict]]:
    """Derive TTFT and TPOT statistics matching ``PerformanceMetrics.tpot`` semantics."""
    if ttft_buf.size == 0 or np.isnan(ttft_buf).all():
        return None, None

    if not np.isnan(ttft_buf).any():
        decode_dt = lat_buf - ttft_buf
        valid = (out_buf > 1) & (decode_dt >= 0.0) & ~np.isnan(decode_dt)
        if valid.all():
            tpot_buf = decode_dt / (out_buf - 1)
        else:
            tpot_buf = decode_dt[valid] / (out_buf[valid] - 1)
        ttft_stats, _, _ = _array_stats(ttft_buf, destroy=False)
        tpot_stats = _array_stats(tpot_buf, destroy=False)[0] if tpot_buf.size else None
        return ttft_stats, tpot_stats

    valid_ttft = ~np.isnan(ttft_buf)
    ttft_clean = ttft_buf[valid_ttft]
    if ttft_clean.size == 0:
        return None, None
    ttft_stats, _, _ = _array_stats(ttft_clean, destroy=False)
    out_v = out_buf[valid_ttft]
    dt_v = lat_buf[valid_ttft] - ttft_clean
    tpot_mask = (out_v > 1) & (dt_v >= 0.0) & ~np.isnan(dt_v)
    tpot_stats = _array_stats(dt_v[tpot_mask] / (out_v[tpot_mask] - 1), destroy=False)[0] if tpot_mask.any() else None
    return ttft_stats, tpot_stats


class PerfCollector:
    """Thread-safe collector for per-request performance metrics during evaluation.

    Usage::

        collector = PerfCollector()
        # single-turn: one record per sample
        collector.record(perf, sample_index=sample_id, turn_index=0)
        # multi-turn: one record per assistant message
        for t, msg in enumerate(assistant_messages):
            collector.record(msg.perf_metrics, sample_index=sample_id, turn_index=t)
        # aggregate (main thread, after the pool finishes)
        summary = collector.get_summary()
    """

    def __init__(self) -> None:
        self._records: List[_PerfRecord] = []

    # ------------------------------------------------------------------ #
    # Data ingestion                                                       #
    # ------------------------------------------------------------------ #

    @thread_safe
    def record(
        self,
        perf: PerformanceMetrics,
        sample_index: Optional[Any] = None,
        turn_index: Optional[int] = None,
    ) -> None:
        """Append one request's metrics to the internal store (thread-safe).

        Args:
            perf: A :class:`PerformanceMetrics` instance from a completed
                inference call.
            sample_index: Optional sample identifier to correlate records
                back to a specific sample (useful for multi-turn dumps).
            turn_index: Optional 0-based turn index inside a sample. ``None``
                or ``0`` for single-turn benchmarks.
        """
        self._records.append(_PerfRecord(perf=perf, sample_index=sample_index, turn_index=turn_index))

    @thread_safe
    def _get_records(self) -> List[_PerfRecord]:
        """Return a snapshot of collected records (thread-safe)."""
        return list(self._records)

    # ------------------------------------------------------------------ #
    # Aggregation                                                          #
    # ------------------------------------------------------------------ #

    def get_summary(self) -> Optional[PerfSummary]:
        """Compute aggregate statistics across all recorded requests.

        Returns:
            A :class:`PerfSummary` instance with avg/min/max/std, throughput,
            token usage, and percentile breakdowns for each available metric.
            ``None`` when no requests have been recorded.
        """
        records = self._get_records()
        if not records:
            return None

        n = len(records)
        samples = list(map(_GET_PERF, records))

        lat_buf = np.fromiter(map(_GET_LATENCY, samples), dtype=np.float64, count=n)
        ttft_buf = np.fromiter(map(_GET_TTFT, samples), dtype=np.float64, count=n)
        try:
            in_int = np.fromiter(map(_GET_INPUT_TOKENS, samples), dtype=np.int64, count=n)
            out_int = np.fromiter(map(_GET_OUTPUT_TOKENS, samples), dtype=np.int64, count=n)
            is_int_tokens = True
        except (TypeError, ValueError, OverflowError):
            in_flt = np.fromiter(map(_GET_INPUT_TOKENS, samples), dtype=np.float64, count=n)
            out_flt = np.fromiter(map(_GET_OUTPUT_TOKENS, samples), dtype=np.float64, count=n)
            is_int_tokens = False

        ttft_stats, tpot_stats = _compute_streaming_stats(lat_buf, ttft_buf, out_int if is_int_tokens else out_flt)
        latency_stats, avg_latency, _ = _array_stats(lat_buf, destroy=True)

        if is_int_tokens:
            in_min, in_max = int(in_int.min()), int(in_int.max())
            if n >= _PARTITION_MIN_SIZE and 0 <= in_min and in_max <= _MAX_HIST_RANGE:
                input_stats, _, total_in_int = _int_array_stats(in_int)
                in_reusable = True
            else:
                input_stats, _, total_in = _array_stats(in_int.astype(np.float64), destroy=True)
                total_in_int = int(total_in)
                in_reusable = False

            out_min, out_max = int(out_int.min()), int(out_int.max())
            if n >= _PARTITION_MIN_SIZE and 0 <= out_min and out_max <= _MAX_HIST_RANGE:
                output_stats, _, total_out_int = _int_array_stats(out_int)
            else:
                output_stats, _, total_out = _array_stats(out_int.astype(np.float64), destroy=True)
                total_out_int = int(total_out)

            avg_output = total_out_int / n
            if in_reusable:
                in_int += out_int
                if n >= _PARTITION_MIN_SIZE and 0 <= int(in_int.min()) and int(in_int.max()) <= _MAX_HIST_RANGE:
                    total_stats, _, total_toks_int = _int_array_stats(in_int)
                else:
                    total_stats, _, total_toks = _array_stats(in_int.astype(np.float64), destroy=True)
                    total_toks_int = int(total_toks)
            else:
                np.add(in_int, out_int, out=lat_buf)
                total_stats, _, total_toks = _array_stats(lat_buf, destroy=True)
                total_toks_int = int(total_toks)
        else:
            avg_output = float(out_flt.mean()) if n else 0.0
            np.add(in_flt, out_flt, out=lat_buf)
            input_stats, _, total_in = _array_stats(in_flt, destroy=True)
            output_stats, _, total_out = _array_stats(out_flt, destroy=True)
            total_stats, _, total_toks = _array_stats(lat_buf, destroy=True)
            total_in_int = int(total_in)
            total_out_int = int(total_out)
            total_toks_int = int(total_toks)

        throughput = {
            'avg_output_tps': round(avg_output / avg_latency, 2) if avg_latency > 0 else 0.0,
            'avg_req_ps': round(1.0 / avg_latency, 4) if avg_latency > 0 else 0.0,
        }
        usage = {
            'input_tokens': input_stats,
            'output_tokens': output_stats,
            'total_tokens': total_stats,
            'total_input_tokens': total_in_int,
            'total_output_tokens': total_out_int,
            'total_tokens_count': total_toks_int,
        }

        return PerfSummary(
            n_samples=n,
            latency=latency_stats,
            throughput=throughput,
            usage=usage,
            ttft=ttft_stats,
            tpot=tpot_stats,
        )

    # ------------------------------------------------------------------ #
    # Serialization                                                        #
    # ------------------------------------------------------------------ #

    def get_per_sample_records(self) -> List[Dict[str, Any]]:
        """Return a list of per-request metric dictionaries.

        Each entry has ``sample_index`` (the sample id passed to ``record``,
        falling back to insertion order when absent), ``turn_index`` (0-based
        turn position inside the sample, ``None`` for single-turn), plus all
        fields from :class:`PerformanceMetrics`.
        """
        records = self._get_records()

        out: List[Dict[str, Any]] = []
        append = out.append
        for i, r in enumerate(records):
            s = r.perf
            lat = s.latency
            ttft = s.ttft
            in_tok = s.input_tokens
            out_tok = s.output_tokens
            record: Dict[str, Any] = {
                'sample_index': r.sample_index if r.sample_index is not None else i,
                'turn_index': r.turn_index,
                'latency': lat,
                'input_tokens': in_tok,
                'output_tokens': out_tok,
            }
            if ttft is not None:
                record['ttft'] = ttft
                if out_tok > 1:
                    decode_time = lat - ttft
                    if decode_time >= 0.0:
                        record['tpot'] = decode_time / (out_tok - 1)
            append(record)
        return out

    def get_perf_dict(self) -> Dict[str, Any]:
        """Return a dict suitable for embedding in a report JSON.

        Returns:
            Dict with ``summary`` key (nested structure by metric category), or
            empty dict when no requests have been collected.
        """
        summary = self.get_summary()
        if summary is None:
            return {}
        return {'summary': summary.to_dict()}
