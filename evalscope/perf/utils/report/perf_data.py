"""Data loading utilities for perf benchmark HTML reports.

Provides:
  - RunLoader  class: discovers and loads runs from an output directory

Data models (BenchmarkSummary, PercentileResult, RequestRecord, RunData)
are defined in :mod:`evalscope.perf.utils.perf_models` and re-exported here
for backward compatibility.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from typing import Dict, List, Optional, Tuple

from evalscope.perf.utils.perf_models import BenchmarkSummary, PercentileResult, RequestRecord, RunData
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

# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

# Patterns for recognized run directory names
_PARALLEL_RE = re.compile(r'^parallel_(\d+)_number_(\d+)$')
_RATE_RE = re.compile(r'^rate_(-?[\d.]+)_number_(\d+)$')
# SLA auto-tune stores each repetition under sla_tuning/ (see sla_run.py).
_SLA_DIR_RE = re.compile(r'^sla_(parallel|rate)_(-?[\d.]+)_run_(\d+)$')
_SLA_REL_RE = re.compile(r'^sla_tuning/sla_(parallel|rate)_(-?[\d.]+)_run_(\d+)$')


def _is_recognized_run_name(dir_name: str) -> bool:
    """Return True for a perf run directory name the dashboard can open."""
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


class RunLoader:
    """Discovers and loads all benchmark runs from an output directory.

    Recognized sub-directory patterns:

    * ``parallel_<N>_number_<M>`` – closed-loop / fixed-concurrency mode
    * ``rate_<R>_number_<M>``     – open-loop / fixed-rate mode
    * ``sla_tuning/sla_<parallel|rate>_<value>_run_<i>`` – SLA auto-tune probes

    SLA tuning repeats each pressure. The loader keeps the lowest run index
    that has ``benchmark_summary.json`` so sweep charts stay one point per
    pressure. Later repetitions remain on disk for ``sla_summary.json``.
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
        if not _is_recognized_run_name(dir_name):
            return None
        return RunLoader._load_single(run_dir, dir_name, with_requests=with_requests)

    @staticmethod
    def _load_sla_runs(output_dir: str, *, with_requests: bool) -> List[RunData]:
        """Load one SLA probe per tested pressure from ``sla_tuning/``."""
        tuning_dir = os.path.join(output_dir, 'sla_tuning')
        if not os.path.isdir(tuning_dir):
            return []

        # key: (kind, pressure text) -> (run index, directory name)
        chosen: Dict[Tuple[str, str], Tuple[int, str]] = {}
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
            index = int(index_text)
            key = (kind, value)
            current = chosen.get(key)
            if current is None or index < current[0]:
                chosen[key] = (index, entry)

        runs: List[RunData] = []
        for _index, entry in chosen.values():
            dir_name = f'sla_tuning/{entry}'
            run = RunLoader._load_single(
                os.path.join(tuning_dir, entry),
                dir_name,
                with_requests=with_requests,
            )
            if run is not None:
                runs.append(run)
        return runs

    # ── Private helpers ────────────────────────────────────────────────────

    @staticmethod
    def _load_single(run_dir: str, dir_name: str, *, with_requests: bool = True) -> Optional[RunData]:
        summary_dict = RunLoader._load_json(os.path.join(run_dir, 'benchmark_summary.json')) or {}
        percentile_rows = RunLoader._load_json(os.path.join(run_dir, 'benchmark_percentile.json')) or []
        args = RunLoader._load_json(os.path.join(run_dir, 'benchmark_args.json')) or {}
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
            number = int(m_rate.group(2))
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
        )

    # Columns selected for a per-request record (shared by full + paged reads).
    _RESULT_COLUMNS = (
        'SELECT start_time, completed_time, latency, first_chunk_latency, '
        'prompt_tokens, completion_tokens, inter_token_latencies, '
        'time_per_output_token, success FROM result'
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
                cursor.execute(RunLoader._RESULT_COLUMNS)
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
        """Count total, successful, and successful streaming requests."""
        db_path = os.path.join(run_dir, 'benchmark_data.db')
        if not os.path.exists(db_path):
            return None
        try:
            with sqlite3.connect(db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    'SELECT COUNT(*), '
                    'SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END), '
                    'SUM(CASE WHEN success = 1 AND is_stream = 1 THEN 1 ELSE 0 END) '
                    'FROM result'
                )
                row = cursor.fetchone()
                if row is None:
                    return None
                return {
                    'total': int(row[0] or 0),
                    'successful': int(row[1] or 0),
                    'stream_successful': int(row[2] or 0),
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
                cursor.execute(
                    f'{RunLoader._RESULT_COLUMNS}{where} ORDER BY rowid LIMIT ? OFFSET ?',
                    (limit, offset),
                )
                for row in cursor.fetchall():
                    records.append(RunLoader._row_to_record(dict(row)))
        except Exception as exc:
            logger.warning(f'Failed to query DB {db_path}: {exc}')
            return [], 0

        return records, total
