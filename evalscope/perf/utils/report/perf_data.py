"""Data loading utilities for perf benchmark HTML reports.

Provides:
  - RunLoader  class: discovers and loads runs from an output directory

Data models (BenchmarkSummary, PercentileResult, RequestRecord, RunData)
are defined in :mod:`evalscope.perf.utils.perf_models` and re-exported here
for backward compatibility.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import pickle
import pickletools
import re
import sqlite3
from typing import Dict, List, Optional, Tuple

from evalscope.perf.utils.perf_constants import PercentileMetrics
from evalscope.perf.utils.perf_models import (
    BenchmarkSummary,
    PercentileResult,
    RequestRecord,
    RunData,
    response_details,
)
from evalscope.utils.logger import get_logger

# Re-export for backward compatibility
__all__ = [
    'BenchmarkSummary',
    'PercentileResult',
    'RequestRecord',
    'RunData',
    'RunLoader',
]

logger = get_logger()

# Archived chunks use db_util.encode_data. Only accept the scalar/list/dict
# opcodes of JSON data, never object constructors, extensions or callables.
_JSON_OPS = frozenset(
    'PROTO FRAME STOP MARK NONE NEWTRUE NEWFALSE BININT BININT1 BININT2 LONG1 BINFLOAT '
    'SHORT_BINUNICODE BINUNICODE EMPTY_DICT EMPTY_LIST APPEND APPENDS SETITEM SETITEMS '
    'MEMOIZE BINGET LONG_BINGET'.split()
)


class _DataReader(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> None:
        raise pickle.UnpicklingError('Object references are not supported')


def _legacy_response_details(encoded: str | None) -> dict:
    """Decode legacy rows only. New archives store the three scalar fields directly."""
    if not encoded:
        return {}
    try:
        raw = base64.b64decode(encoded, validate=True)
        if any(op.name not in _JSON_OPS for op, _, _ in pickletools.genops(raw)):
            return {}
        messages = _DataReader(io.BytesIO(raw)).load()
    except (ValueError, TypeError, OverflowError, EOFError, pickle.UnpicklingError):
        return {}

    return response_details(messages)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

# Patterns for recognized run directory names
_PARALLEL_RE = re.compile(r'^parallel_(\d+)_number_(\d+)$')
_RATE_RE = re.compile(r'^rate_(-?[\d.]+)_number_(\d+)$')
# SLA auto-tune stores each repetition under sla_tuning/ (see sla_run.py).
_SLA_DIR_RE = re.compile(r'^sla_(parallel|rate)_(-?[\d.]+)_run_(\d+)$')
_SLA_REL_RE = re.compile(r'^sla_tuning/sla_(parallel|rate)_(-?[\d.]+)_run_(\d+)$')


def _is_perf_run_name(dir_name: str) -> bool:
    """Return True for a perf run directory name the dashboard can open, including an SLA probe."""
    normalized = dir_name.replace('\\', '/')
    return bool(_PARALLEL_RE.match(normalized) or _RATE_RE.match(normalized) or _SLA_REL_RE.match(normalized))


def _request_count(args: Dict, summary: BenchmarkSummary) -> int:
    """Prefer the configured request count, then the recorded total."""
    raw = args.get('number', summary.total_requests)
    if isinstance(raw, list):
        raw = raw[0] if raw else summary.total_requests
    if isinstance(raw, bool):
        return summary.total_requests
    try:
        number = int(raw)
    except (TypeError, ValueError):
        return summary.total_requests
    if number > 0:
        return number
    return summary.total_requests


def _recorded_parallel(raw: object) -> Optional[int]:
    """Return a positive concurrency count, or None when *raw* is not one."""
    if isinstance(raw, list):
        raw = raw[0] if raw else None
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    if value > 0:
        return value
    return None


def _sla_identity(dir_name: str, args: Dict, summary: BenchmarkSummary) -> Optional[Tuple[int, int, Optional[float]]]:
    """Map an SLA probe directory to ``(parallel, number, rate)``.

    ``rate`` is ``None`` for closed-loop probes. Rate probes keep the fixed
    concurrency recorded on the run (summary ``Concurrency``, else args
    ``parallel``); ``0`` means that value was not a positive count. Returns
    ``None`` when the directory name is not an SLA probe or the pressure
    value is not usable.
    """
    leaf = dir_name.replace('\\', '/').rsplit('/', 1)[-1]
    match = _SLA_DIR_RE.match(leaf)
    if match is None:
        return None
    kind, raw_value = match.group(1), match.group(2)
    try:
        value = float(raw_value)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    number = _request_count(args, summary)
    if kind == 'parallel':
        if value <= 0 or not value.is_integer():
            return None
        return int(value), number, None
    # The directory name only carries the swept rate. sla_run keeps
    # fixed_parallel, and metrics_consumer records it as Concurrency.
    parallel = _recorded_parallel(summary.concurrency)
    if parallel is None:
        parallel = _recorded_parallel(args.get('parallel'))
    return 0 if parallel is None else parallel, number, value


def _summary_alias(attr: str) -> str:
    """JSON key for a :class:`BenchmarkSummary` attribute."""
    field = BenchmarkSummary.model_fields[attr]
    return str(field.alias or attr)


def _finite_number(value: object) -> Optional[float]:
    """Return *value* as a finite float, or None when it is not a real measurement."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _recorded_summary(summary: BenchmarkSummary) -> Dict[str, object]:
    """Copy only fields that were present in the source summary."""
    payload: Dict[str, object] = {}
    for name, field in BenchmarkSummary.model_fields.items():
        if name not in summary.model_fields_set:
            continue
        payload[str(field.alias or name)] = getattr(summary, name)
    return payload


def _sum_attr(summaries: List[BenchmarkSummary], attr: str) -> Optional[float]:
    """Sum *attr* across summaries that recorded it. None when none of them did."""
    if not any(attr in summary.model_fields_set for summary in summaries):
        return None
    total = 0.0
    for summary in summaries:
        if attr not in summary.model_fields_set:
            continue
        number = _finite_number(getattr(summary, attr))
        if number is None:
            continue
        total += number
    return total


def _mean_throughput(summaries: List[BenchmarkSummary], attr: str) -> Optional[float]:
    """Mean throughput across repeats.

    A repeat with no successful request contributes 0. A negative recorded value
    (``-1``, unmeasured) is not a throughput and is treated the same way. Returns
    None when a successful repeat did not record a usable value.
    """
    if not any(attr in summary.model_fields_set for summary in summaries):
        return None
    values: List[float] = []
    for summary in summaries:
        if summary.succeed_requests <= 0:
            values.append(0.0)
            continue
        if attr not in summary.model_fields_set:
            return None
        number = _finite_number(getattr(summary, attr))
        if number is None or number < 0:
            return None
        values.append(number)
    if not values:
        return None
    return sum(values) / len(values)


def _mean_successful(summaries: List[BenchmarkSummary], attr: str) -> Optional[float]:
    """Mean of a latency or per-request field over repeats that had a success.

    Failed repeats record ``-1`` for unmeasured latencies. Averaging those in
    would make the point look faster than any successful repeat.
    """
    values: List[float] = []
    for summary in summaries:
        if summary.succeed_requests <= 0 or attr not in summary.model_fields_set:
            continue
        number = _finite_number(getattr(summary, attr))
        if number is None or number < 0:
            continue
        values.append(number)
    if not values:
        return None
    return sum(values) / len(values)


def _request_gate_passed(summaries: List[BenchmarkSummary]) -> bool:
    """Match the SLA request gate: every repeat must count and fully succeed."""
    return all(
        summary.total_requests > 0 and summary.succeed_requests == summary.total_requests for summary in summaries
    )


def _average_percentiles(results: List[PercentileResult]) -> PercentileResult:
    """Average percentile rows that share a label. Rows come from successful repeats."""
    if len(results) == 1:
        return results[0]
    width = min(len(result.rows) for result in results)
    merged_rows: List[dict] = []
    for index in range(width):
        template = results[0].rows[index]
        merged: Dict[str, object] = {PercentileMetrics.PERCENTILES: template.percentile}
        totals: Dict[str, float] = {}
        counts: Dict[str, int] = {}
        for result in results:
            row = result.rows[index]
            if row.percentile != template.percentile:
                continue
            for key, value in row.to_dict().items():
                if key == PercentileMetrics.PERCENTILES:
                    continue
                number = _finite_number(value)
                if number is None:
                    continue
                totals[key] = totals.get(key, 0.0) + number
                counts[key] = counts.get(key, 0) + 1
        for key, total in totals.items():
            merged[key] = total / counts[key]
        merged_rows.append(merged)
    return PercentileResult.from_list(merged_rows)


_SUM_FIELDS = (
    'time_taken',
    'total_requests',
    'succeed_requests',
    'stream_requests',
    'non_stream_requests',
)
_THROUGHPUT_FIELDS = (
    'request_throughput',
    'output_token_throughput',
    'total_token_throughput',
    'input_token_throughput',
    'output_token_throughput_per_device',
    'total_token_throughput_per_device',
)
_SUCCESS_MEAN_FIELDS = (
    'avg_latency',
    'avg_ttft',
    'avg_tpot',
    'avg_itl',
    'avg_steady_itl',
    'avg_pd_handoff_latency',
    'avg_pd_handoff_overhead',
    'avg_input_tokens',
    'avg_output_tokens',
    'avg_turns',
    'avg_cached_percent',
    'cache_request_coverage_percent',
    'cache_token_coverage_percent',
    'avg_first_turn_ttft',
    'avg_subsequent_turn_ttft',
    'avg_decoded_tokens_per_iter',
    'approx_spec_acceptance_rate',
)


def _aggregate_sla_repeats(repeats: List[RunData]) -> RunData:
    """Fold every repeat of one pressure into a single dashboard point.

    Request counts are summed, so the success rate is the SLA rate (successes
    over all requests) rather than the first probe's rate. Throughput is the
    mean across repeats, with an all-failed repeat contributing 0. Latencies
    are averaged only over repeats that produced a success.
    """
    summaries = [run.summary for run in repeats]
    payload = _recorded_summary(summaries[0])
    for attr in _SUM_FIELDS:
        total = _sum_attr(summaries, attr)
        if total is not None:
            payload[_summary_alias(attr)] = total
    total_requests = _sum_attr(summaries, 'total_requests')
    succeed_requests = _sum_attr(summaries, 'succeed_requests')
    if total_requests is not None and succeed_requests is not None:
        payload[_summary_alias('failed_requests')] = total_requests - succeed_requests
    for attr in _THROUGHPUT_FIELDS:
        mean = _mean_throughput(summaries, attr)
        if mean is not None:
            payload[_summary_alias(attr)] = mean
    for attr in _SUCCESS_MEAN_FIELDS:
        mean = _mean_successful(summaries, attr)
        if mean is not None:
            payload[_summary_alias(attr)] = mean

    # Match the SLA tuner: a responding repeat with no decode interval leaves TPOT
    # unmeasured for the whole point, so it is not averaged from the other repeats.
    responding = [summary for summary in summaries if summary.succeed_requests > 0]
    tpot_measured = bool(responding) and all(
        'avg_tpot' in summary.model_fields_set
        and _finite_number(summary.avg_tpot) is not None
        and summary.avg_tpot >= 0
        for summary in responding
    )
    if responding and not tpot_measured:
        payload.pop(_summary_alias('avg_tpot'), None)
    # Same rule for TTFT: a responding repeat with no observed first token (for example an
    # SSE stream that only sent the finish event and usage) leaves the point's TTFT unmeasured.
    ttft_measured = bool(responding) and all(
        'avg_ttft' in summary.model_fields_set
        and _finite_number(summary.avg_ttft) is not None
        and summary.avg_ttft >= 0
        for summary in responding
    )
    if responding and not ttft_measured:
        payload.pop(_summary_alias('avg_ttft'), None)

    successful_percentiles = [
        run.percentiles for run in repeats if run.summary.succeed_requests > 0 and run.percentiles.rows
    ]
    percentiles = _average_percentiles(successful_percentiles) if successful_percentiles else repeats[0].percentiles
    if successful_percentiles and not all(
        any(row.tpot is not None and _finite_number(row.tpot) is not None for row in result.rows)
        for result in successful_percentiles
    ):
        percentiles = percentiles.model_copy(
            update={'rows': [row.model_copy(update={'tpot': None}) for row in percentiles.rows]}
        )
    if successful_percentiles and not all(
        any(row.ttft is not None and _finite_number(row.ttft) is not None for row in result.rows)
        for result in successful_percentiles
    ):
        percentiles = percentiles.model_copy(
            update={'rows': [row.model_copy(update={'ttft': None}) for row in percentiles.rows]}
        )
    requests: List[RequestRecord] = []
    for run in repeats:
        requests.extend(run.requests)
    return repeats[0].model_copy(
        update={
            'summary': BenchmarkSummary.from_dict(payload),
            'percentiles': percentiles,
            'requests': requests,
            'repeats': len(repeats),
            'request_gate_passed': _request_gate_passed(summaries),
            'source_dirs': [run.dir_name for run in repeats],
        }
    )


class RunLoader:
    """Discovers and loads all benchmark runs from an output directory.

    Recognized sub-directory patterns:

    * ``parallel_<N>_number_<M>`` – closed-loop / fixed-concurrency mode
    * ``rate_<R>_number_<M>``     – open-loop / fixed-rate mode
    * ``sla_tuning/sla_<parallel|rate>_<value>_run_<i>`` – SLA auto-tune probes

    SLA tuning repeats each pressure. Repeats of one pressure are aggregated
    into a single point (summed request counts, mean throughput) so the
    dashboard success rate matches the SLA probe instead of the first repeat.
    """

    @staticmethod
    def load_all(output_dir: str, *, with_requests: bool = True) -> List[RunData]:
        """Walk *output_dir* for run subdirectories and return sorted runs.

        Set *with_requests* to ``False`` to skip reading the per-request SQLite
        DB (``benchmark_data.db``). Summary/percentile metadata is cheap to load,
        so list/detail endpoints that only need aggregates should pass ``False``
        to avoid pulling every historical request row into memory.
        """
        if not os.path.isdir(output_dir):
            return []

        runs: List[RunData] = []
        for entry in sorted(os.listdir(output_dir)):
            run_dir = os.path.join(output_dir, entry)
            if not os.path.isdir(run_dir):
                continue
            if not (_PARALLEL_RE.match(entry) or _RATE_RE.match(entry)):
                continue
            run = RunLoader._load_single(run_dir, entry, with_requests=with_requests)
            if run is not None:
                runs.append(run)

        runs.extend(RunLoader._load_sla_runs(output_dir, with_requests=with_requests))
        return sorted(runs, key=lambda r: (r.sort_key, r.number))

    @staticmethod
    def load_run(run_dir: str, dir_name: str, *, with_requests: bool = True) -> Optional[RunData]:
        """Load a single run sub-directory (``parallel_*``/``rate_*`` or one SLA probe).

        Useful when only one run's per-request data is needed (e.g. a single
        per-request chart) so the sibling runs' DBs stay untouched.
        """
        if not _is_perf_run_name(dir_name):
            return None
        return RunLoader._load_single(run_dir, dir_name, with_requests=with_requests)

    @staticmethod
    def _load_sla_runs(output_dir: str, *, with_requests: bool) -> List[RunData]:
        """Load one aggregated point per SLA pressure from ``sla_tuning/``."""
        tuning_dir = os.path.join(output_dir, 'sla_tuning')
        if not os.path.isdir(tuning_dir):
            return []

        # key: (kind, pressure text) -> [(run index, directory name), ...]
        grouped: Dict[Tuple[str, str], List[Tuple[int, str]]] = {}
        try:
            entries = os.listdir(tuning_dir)
        except OSError:
            return []
        for entry in entries:
            match = _SLA_DIR_RE.match(entry)
            if match is None:
                continue
            if not os.path.isfile(os.path.join(tuning_dir, entry, 'benchmark_summary.json')):
                continue
            kind, value, index_text = match.group(1), match.group(2), match.group(3)
            grouped.setdefault((kind, value), []).append((int(index_text), entry))

        runs: List[RunData] = []
        for key in sorted(grouped):
            loaded: List[RunData] = []
            for _index, entry in sorted(grouped[key]):
                dir_name = f'sla_tuning/{entry}'
                run = RunLoader._load_single(
                    os.path.join(tuning_dir, entry),
                    dir_name,
                    with_requests=with_requests,
                )
                if run is not None:
                    loaded.append(run)
            if not loaded:
                continue
            if len(loaded) == 1:
                runs.append(loaded[0])
                continue
            runs.append(_aggregate_sla_repeats(loaded))
        return runs

    # ── Private helpers ────────────────────────────────────────────────────

    @staticmethod
    def _load_single(run_dir: str, dir_name: str, *, with_requests: bool = True) -> Optional[RunData]:
        summary_dict = RunLoader._load_json(os.path.join(run_dir, 'benchmark_summary.json')) or {}
        percentile_rows = RunLoader._load_json(os.path.join(run_dir, 'benchmark_percentile.json')) or []
        args = RunLoader._load_json(os.path.join(run_dir, 'benchmark_args.json')) or {}
        # A replay can route each record to a different model. Normalize the
        # display identity once for historical and newly generated reports.
        trace = args.get('dataset') == 'workload_trace'
        if trace and not args.get('model'):
            args['model'] = args.get('model_id') or args['dataset']
        requests = RunLoader._load_db(run_dir) if with_requests else []

        summary = BenchmarkSummary.from_dict(summary_dict)
        percentiles = (
            PercentileResult.from_list(percentile_rows)
            if isinstance(percentile_rows, list)
            else PercentileResult.from_transposed(percentile_rows)
        )

        m_parallel = _PARALLEL_RE.match(dir_name)
        m_rate = _RATE_RE.match(dir_name)
        leaf = dir_name.replace('\\', '/').rsplit('/', 1)[-1]
        if m_parallel:
            parallel = int(m_parallel.group(1))
            number = int(m_parallel.group(2))
            rate = None
        elif m_rate:
            # open-loop mode: parallel has no meaningful value; use 0 as a
            # placeholder.  The real ordering key is the rate field.
            parallel = 0
            # The directory is named before replay resolves the actual record count.
            number = summary.total_requests if trace else int(m_rate.group(2))
            rate = float(m_rate.group(1))
        elif _SLA_DIR_RE.match(leaf):
            sla_identity = _sla_identity(dir_name, args, summary)
            if sla_identity is None:
                return None
            parallel, number, rate = sla_identity
        else:
            parallel = summary.concurrency
            number = summary.total_requests
            rate = None

        return RunData(
            dir_name=dir_name,
            parallel=parallel,
            number=number,
            rate=rate,
            summary=summary,
            percentiles=percentiles,
            args=args,
            requests=requests,
        )

    @staticmethod
    def _load_json(path: str):
        try:
            with open(path, 'r', encoding='utf-8') as fh:
                return json.load(fh)
        except Exception:
            return None

    @staticmethod
    def _row_to_record(d: dict) -> RequestRecord:
        """Convert a raw ``result`` DB row dict into a :class:`RequestRecord`.

        The DB stores all latency fields in seconds; they are converted to ms
        here so callers always see millisecond values.
        """
        itl_raw = d.get('inter_token_latencies')
        try:
            itl: List[float] = json.loads(itl_raw) if isinstance(itl_raw, str) else []
        except (json.JSONDecodeError, TypeError):
            itl = []

        fcl = d.get('first_chunk_latency')
        tpot = d.get('time_per_output_token')
        return RequestRecord(
            start_time=float(d.get('start_time') or 0),
            completed_time=float(d.get('completed_time') or 0),
            latency=float(d.get('latency') or 0),
            first_chunk_latency=(fcl * 1000) if fcl is not None else None,
            prompt_tokens=int(d.get('prompt_tokens') or 0),
            completion_tokens=int(d.get('completion_tokens') or 0),
            inter_token_latencies=[v * 1000 for v in itl],
            time_per_output_token=(tpot * 1000) if tpot is not None else None,
            success=bool(d.get('success', 0)),
            finish_reason=d.get('finish_reason'),
            reasoning_tokens=d.get('reasoning_tokens'),
            text_tokens=d.get('text_tokens'),
        )

    # Columns selected for a per-request record (shared by full + paged reads).
    _RESULT_COLUMNS = (
        'start_time, completed_time, latency, first_chunk_latency, '
        'prompt_tokens, completion_tokens, inter_token_latencies, '
        'time_per_output_token, success'
    )

    @staticmethod
    def _load_db(run_dir: str) -> List[RequestRecord]:
        db_path = os.path.join(run_dir, 'benchmark_data.db')
        if not os.path.exists(db_path):
            return []

        records: List[RequestRecord] = []
        try:
            with sqlite3.connect(db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute(f'SELECT {RunLoader._RESULT_COLUMNS} FROM result')
                for row in cursor.fetchall():
                    records.append(RunLoader._row_to_record(dict(row)))
        except Exception as exc:
            logger.warning(f'Failed to read DB {db_path}: {exc}')

        return records

    @staticmethod
    def _status_filter(status: Optional[str]) -> str:
        """Return the SQL WHERE clause for a 'success'|'failed'|None *status*."""
        if status == 'success':
            return ' WHERE success = 1'
        if status == 'failed':
            return ' WHERE success = 0'
        return ''

    @staticmethod
    def count_requests(run_dir: str) -> int:
        """Return the number of per-request rows in ``benchmark_data.db`` (0 if none).

        Runs a ``SELECT COUNT(*)`` so no request rows are materialised in memory.
        """
        db_path = os.path.join(run_dir, 'benchmark_data.db')
        if not os.path.exists(db_path):
            return 0
        try:
            with sqlite3.connect(db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('SELECT COUNT(*) FROM result')
                row = cursor.fetchone()
                return int(row[0]) if row else 0
        except Exception as exc:
            logger.warning(f'Failed to count DB {db_path}: {exc}')
            return 0

    @staticmethod
    def count_request_samples(run_dir: str) -> Optional[dict]:
        """Count request outcomes and samples with an observed TTFT."""
        db_path = os.path.join(run_dir, 'benchmark_data.db')
        if not os.path.exists(db_path):
            return None
        try:
            with sqlite3.connect(db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    'SELECT COUNT(*), '
                    'SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END), '
                    'SUM(CASE WHEN success = 1 AND is_stream = 1 THEN 1 ELSE 0 END), '
                    'SUM(CASE WHEN success = 1 AND first_chunk_latency IS NOT NULL THEN 1 ELSE 0 END), '
                    'SUM(CASE WHEN success = 1 AND is_stream = 1 AND first_chunk_latency IS NOT NULL '
                    'THEN 1 ELSE 0 END) '
                    'FROM result'
                )
                row = cursor.fetchone()
                if row is None:
                    return None
                return {
                    'total': int(row[0] or 0),
                    'successful': int(row[1] or 0),
                    'stream_successful': int(row[2] or 0),
                    'ttft': int((row[4] if row[2] else row[3]) or 0),
                }
        except Exception as exc:
            logger.warning(f'Failed to count request samples in {db_path}: {exc}')
            return None

    @staticmethod
    def query_requests(
        run_dir: str,
        *,
        status: Optional[str] = None,
        offset: int = 0,
        limit: int = 50,
    ) -> Tuple[List[RequestRecord], int]:
        """Return a page of request records plus the total matching count.

        Uses SQL ``LIMIT``/``OFFSET`` (ordered by ``rowid``) and a ``COUNT(*)`` so
        only the requested page is read into memory instead of the whole table.
        *status* may be ``'success'``, ``'failed'`` or ``None`` (no filter).
        """
        db_path = os.path.join(run_dir, 'benchmark_data.db')
        if not os.path.exists(db_path):
            return [], 0

        where = RunLoader._status_filter(status)
        records: List[RequestRecord] = []
        total = 0
        try:
            with sqlite3.connect(db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute(f'SELECT COUNT(*) FROM result{where}')
                count_row = cursor.fetchone()
                total = int(count_row[0]) if count_row else 0
                columns = RunLoader._RESULT_COLUMNS
                available = {row[1] for row in cursor.execute('PRAGMA table_info(result)')}
                if {'finish_reason', 'reasoning_tokens', 'text_tokens'} <= available:
                    columns += ', finish_reason, reasoning_tokens, text_tokens'
                elif 'response_messages' in available:
                    # Bound the encoded payload on the legacy path.
                    columns += (
                        ', CASE WHEN length(CAST(response_messages AS BLOB)) <= 4194304 '
                        'THEN response_messages END AS response_messages'
                    )
                cursor.execute(
                    f'SELECT {columns} FROM result{where} ORDER BY rowid LIMIT ? OFFSET ?',
                    (limit, offset),
                )
                for row in cursor:
                    values = dict(row)
                    if 'response_messages' in values:
                        values.update(_legacy_response_details(values.pop('response_messages')))
                    records.append(RunLoader._row_to_record(values))
        except Exception as exc:
            logger.warning(f'Failed to query DB {db_path}: {exc}')
            return [], 0

        return records, total

    @staticmethod
    def load_requests_across(run_dirs: List[str]) -> List[RequestRecord]:
        """Load all request records from the selected point's databases."""
        return [record for run_dir in run_dirs for record in RunLoader._load_db(run_dir)]

    @staticmethod
    def count_requests_across(run_dirs: List[str]) -> int:
        """Sum per-request rows across repeat databases."""
        return sum(RunLoader.count_requests(run_dir) for run_dir in run_dirs)

    @staticmethod
    def count_request_samples_across(run_dirs: List[str]) -> Optional[dict]:
        """Sum request outcomes and samples with an observed TTFT across repeat databases."""
        totals = {'total': 0, 'successful': 0, 'stream_successful': 0, 'ttft': 0}
        found = False
        for run_dir in run_dirs:
            samples = RunLoader.count_request_samples(run_dir)
            if samples is None:
                continue
            found = True
            for key in totals:
                totals[key] += int(samples[key])
        if not found:
            return None
        return totals

    @staticmethod
    def query_requests_across(
        run_dirs: List[str],
        *,
        status: Optional[str] = None,
        offset: int = 0,
        limit: int = 50,
    ) -> Tuple[List[RequestRecord], int]:
        """Page request rows across SLA repeat databases, in directory order.

        ``rowid`` ordering stays inside each database. Repeats are concatenated
        from the earliest run index to the latest, which is the order of *run_dirs*.
        """
        records: List[RequestRecord] = []
        total = 0
        remaining_offset = max(0, offset)
        remaining = max(0, limit)
        for run_dir in run_dirs:
            _ignored, count = RunLoader.query_requests(run_dir, status=status, offset=0, limit=0)
            total += count
            if remaining <= 0 or count <= 0:
                continue
            if remaining_offset >= count:
                remaining_offset -= count
                continue
            chunk, _count = RunLoader.query_requests(
                run_dir,
                status=status,
                offset=remaining_offset,
                limit=remaining,
            )
            records.extend(chunk)
            remaining -= len(chunk)
            remaining_offset = 0
        return records, total
