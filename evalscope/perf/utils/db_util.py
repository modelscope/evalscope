import array
import base64
import json
import math
import os
import pickle
import re
import sqlite3
from contextlib import closing
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
from tabulate import tabulate

from evalscope.perf.arguments import Arguments
from evalscope.perf.utils.benchmark_util import BenchmarkData, BenchmarkMetrics
from evalscope.perf.utils.perf_constants import Metrics, PercentileMetrics
from evalscope.perf.utils.perf_models import BenchmarkSummary, PercentileResult, response_details
from evalscope.perf.utils.trace_metrics import TraceLevelSummary
from evalscope.perf.utils.workload_timeline import WorkloadThroughput, WorkloadTimeline
from evalscope.utils.io_utils import current_time
from evalscope.utils.logger import get_logger

logger = get_logger()


class DatabaseColumns:
    REQUEST = 'request'
    START_TIME = 'start_time'
    INTER_TOKEN_LATENCIES = 'inter_token_latencies'
    SUCCESS = 'success'
    RESPONSE_MESSAGES = 'response_messages'
    COMPLETED_TIME = 'completed_time'
    LATENCY = 'latency'
    FIRST_CHUNK_LATENCY = 'first_chunk_latency'
    PROMPT_TOKENS = 'prompt_tokens'
    COMPLETION_TOKENS = 'completion_tokens'
    MAX_GPU_MEMORY_COST = 'max_gpu_memory_cost'
    TIME_PER_OUTPUT_TOKEN = 'time_per_output_token'
    REQUEST_ID = 'request_id'
    API = 'api'
    IS_STREAM = 'is_stream'
    CACHED_TOKENS = 'cached_tokens'
    FINISH_REASON = 'finish_reason'
    REASONING_TOKENS = 'reasoning_tokens'
    TEXT_TOKENS = 'text_tokens'


def load_prompt(prompt_path_or_text):
    if prompt_path_or_text.startswith('@'):
        with open(prompt_path_or_text[1:], 'r', encoding='utf-8') as file:
            return file.read()
    return prompt_path_or_text


def encode_data(data) -> str:
    """Encodes data using base64 and pickle."""
    return base64.b64encode(pickle.dumps(data)).decode('utf-8')


def write_json_file(data, output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def create_result_table(cursor: sqlite3.Cursor, *, table: Literal['result', 'transition'] = 'result') -> None:
    if table not in ('result', 'transition'):
        raise ValueError(f'Unsupported benchmark table: {table}')
    cursor.execute(
        f"""CREATE TABLE IF NOT EXISTS {table}(
                      {DatabaseColumns.REQUEST} TEXT,
                      {DatabaseColumns.START_TIME} REAL,
                      {DatabaseColumns.INTER_TOKEN_LATENCIES} TEXT,
                      {DatabaseColumns.SUCCESS} INTEGER,
                      {DatabaseColumns.RESPONSE_MESSAGES} TEXT,
                      {DatabaseColumns.COMPLETED_TIME} REAL,
                      {DatabaseColumns.LATENCY} REAL,
                      {DatabaseColumns.FIRST_CHUNK_LATENCY} REAL,
                      {DatabaseColumns.PROMPT_TOKENS} INTEGER,
                      {DatabaseColumns.COMPLETION_TOKENS} INTEGER,
                      {DatabaseColumns.MAX_GPU_MEMORY_COST} REAL,
                      {DatabaseColumns.TIME_PER_OUTPUT_TOKEN} REAL,
                      {DatabaseColumns.REQUEST_ID} TEXT,
                      {DatabaseColumns.IS_STREAM} INTEGER,
                      {DatabaseColumns.CACHED_TOKENS} INTEGER,
                      {DatabaseColumns.FINISH_REASON} TEXT,
                      {DatabaseColumns.REASONING_TOKENS} INTEGER,
                      {DatabaseColumns.TEXT_TOKENS} INTEGER,
                      {DatabaseColumns.API} TEXT
                   )"""
    )


def insert_benchmark_data(
    cursor: sqlite3.Cursor, benchmark_data: BenchmarkData, *, table: Literal['result', 'transition'] = 'result'
) -> None:
    if table not in ('result', 'transition'):
        raise ValueError(f'Unsupported benchmark table: {table}')
    values = {
        DatabaseColumns.REQUEST: benchmark_data.request,
        DatabaseColumns.START_TIME: benchmark_data.start_time,
        DatabaseColumns.INTER_TOKEN_LATENCIES: json.dumps(benchmark_data.inter_chunk_latency),
        DatabaseColumns.SUCCESS: benchmark_data.success,
        DatabaseColumns.RESPONSE_MESSAGES: encode_data(benchmark_data.response_messages),
        DatabaseColumns.COMPLETED_TIME: benchmark_data.completed_time,
        DatabaseColumns.REQUEST_ID: benchmark_data.request_id,
        DatabaseColumns.API: benchmark_data.api,
        DatabaseColumns.IS_STREAM: int(benchmark_data.is_stream),
        **response_details(benchmark_data.response_messages),
    }
    if benchmark_data.success:
        values.update(
            {
                DatabaseColumns.LATENCY: benchmark_data.query_latency,
                DatabaseColumns.FIRST_CHUNK_LATENCY: benchmark_data.first_chunk_latency,
                DatabaseColumns.PROMPT_TOKENS: benchmark_data.prompt_tokens,
                DatabaseColumns.COMPLETION_TOKENS: benchmark_data.completion_tokens,
                DatabaseColumns.MAX_GPU_MEMORY_COST: benchmark_data.max_gpu_memory_cost,
                DatabaseColumns.TIME_PER_OUTPUT_TOKEN: benchmark_data.time_per_output_token,
                DatabaseColumns.CACHED_TOKENS: benchmark_data.cached_tokens,
            }
        )
    columns = ', '.join(values)
    placeholders = ', '.join('?' for _ in values)
    cursor.execute(f'INSERT INTO {table} ({columns}) VALUES ({placeholders})', tuple(values.values()))


def get_output_path(args: Arguments) -> str:
    # Filter illegal filename characters and path separators to prevent path traversal
    name = re.sub(r'[<>:"|?*\\/\0]', '_', args.name or args.model_id)
    if args.no_timestamp:
        output_path = os.path.join(args.outputs_dir, name)
    else:
        current_time_str = current_time().strftime('%Y%m%d_%H%M%S')
        output_path = os.path.join(args.outputs_dir, current_time_str, name)
    if not os.path.exists(output_path):
        os.makedirs(output_path, exist_ok=True)
    logger.info(f'Save the result to: {output_path}')
    return output_path


def get_result_db_path(args: Arguments) -> str:
    result_db_path = os.path.join(args.outputs_dir, 'benchmark_data.db')

    logger.info(f'Save the data base to: {result_db_path}')
    if os.path.exists(result_db_path):
        raise FileExistsError(f'The database file already exists: {result_db_path}')

    return result_db_path


_DEFAULT_PERCENTILES = [1, 5, 10, 25, 50, 75, 90, 95, 99]
_DEFAULT_ALL_PERCENTILES = [0] + _DEFAULT_PERCENTILES + [100]
_DEFAULT_PERCENTILE_LABELS = ['min'] + [f'{p}%' for p in _DEFAULT_PERCENTILES] + ['max']
_EMPTY_PERCENTILE_ROW: List[float] = [float('nan')] * len(_DEFAULT_ALL_PERCENTILES)
_PARTITION_FAST_PATH_MIN_SIZE = 256


def _nearest_rank_index(n: int, percentile: int) -> int:
    """Return the 0-based nearest-rank index for 0 < percentile < 100."""
    if isinstance(percentile, int):
        return (n * percentile + 99) // 100 - 1
    return max(0, math.ceil(n * percentile / 100) - 1)


def _median_inplace(values: List[float]) -> float:
    """Compute exact median by sorting the scratch list in place."""
    values.sort()
    mid = len(values) >> 1
    if len(values) & 1:
        return values[mid]
    return (values[mid - 1] + values[mid]) * 0.5


def _nearest_rank_percentiles_array(
    arr: array.array,
    all_percentiles: List[int],
    scale: float = 1.0,
) -> List[float]:
    """Compute nearest-rank percentiles over a compact double array via O(N) selection.

    Scaling is monotonic in IEEE-754 floating point, so deferring ``scale``
    until the selected order statistics avoids allocating a scaled copy of the
    full sample array while preserving identical rounded results.
    """
    n = len(arr)
    if n == 0:
        return _EMPTY_PERCENTILE_ROW.copy()

    buf = np.frombuffer(arr, dtype=np.float64)
    if np.isnan(buf).any():
        buf = buf[~np.isnan(buf)]
        n = buf.size
        if n == 0:
            return _EMPTY_PERCENTILE_ROW.copy()

    interior_indices: List[int] = []
    for percentile in all_percentiles:
        if 0 < percentile < 100:
            interior_indices.append(_nearest_rank_index(n, percentile))

    if n >= _PARTITION_FAST_PATH_MIN_SIZE and interior_indices:
        buf.partition([0, *interior_indices, n - 1])
    else:
        buf.sort()

    vmin = float(buf[0])
    vmax = float(buf[-1])
    out: List[float] = [0.0] * len(all_percentiles)
    k_ptr = 0
    for pos, percentile in enumerate(all_percentiles):
        if percentile <= 0:
            value = vmin
        elif percentile >= 100:
            value = vmax
        else:
            value = float(buf[interior_indices[k_ptr]])
            k_ptr += 1
        out[pos] = round(value * scale, 4) if scale != 1.0 else round(value, 4)
    return out


def calculate_percentiles(data: List[float], percentiles: List[int]) -> Dict[int, float]:
    """
    Calculate the percentiles for a specific list of data.

    :param data: List of values for a specific metric.
    :param percentiles: List of percentiles to calculate.
    :return: Dictionary of calculated percentiles.
    """
    n_success_queries = len(data)
    if n_success_queries == 0:
        return {percentile: float('nan') for percentile in percentiles}

    sorted_data = sorted(data)
    results: Dict[int, float] = {}
    for percentile in percentiles:
        if percentile <= 0:
            value = sorted_data[0]
        elif percentile >= 100:
            value = sorted_data[-1]
        else:
            # Nearest-rank method: the p-th percentile is the value at rank
            # ceil(p/100 * n) (1-based), i.e. index ceil(p/100 * n) - 1.
            idx = _nearest_rank_index(n_success_queries, percentile)
            value = sorted_data[idx]
        results[percentile] = round(value, 4) if value is not None else float('nan')
    return results


def get_percentile_results(
    result_db_path: str,
    api_type: str = None,
    enable_pd_metrics: bool = False,
) -> PercentileResult:
    """
    Compute and return quantiles for various metrics from the database results.

    Streams rows directly from SQLite into compact ``array('d')`` buffers and
    computes order statistics via O(N) selection without materializing the full
    table or redundant scaled copies in memory.

    :param result_db_path: Path to the SQLite database file.
    :param api_type: The API type (e.g., 'openai', 'openai_embedding', 'openai_rerank').
    :return: :class:`~evalscope.perf.utils.perf_models.PercentileResult` instance.
    """
    is_embedding_rerank = Metrics.is_input_only(api_type)
    loads = json.loads
    all_percentiles = _DEFAULT_ALL_PERCENTILES

    if is_embedding_rerank:
        query_sql = (
            f'SELECT {DatabaseColumns.LATENCY}, {DatabaseColumns.PROMPT_TOKENS} '
            f'FROM result WHERE {DatabaseColumns.SUCCESS}=1'
        )
        latencies = array.array('d')
        input_tokens = array.array('d')
        input_throughput = array.array('d')
        lat_append = latencies.append
        pt_append = input_tokens.append
        tp_append = input_throughput.append

        with closing(sqlite3.connect(result_db_path)) as con:
            for lat, pt in con.execute(query_sql):
                lat_append(lat)
                pt_append(pt)
                if lat is not None and lat > 0:
                    tp_append(pt / lat)

        col_arrays = [
            (PercentileMetrics.LATENCY, latencies, 1.0),
            (PercentileMetrics.INPUT_TOKENS, input_tokens, 1.0),
            (PercentileMetrics.INPUT_THROUGHPUT, input_throughput, 1.0),
        ]
        transposed: Dict[str, list] = {PercentileMetrics.PERCENTILES: _DEFAULT_PERCENTILE_LABELS}
        for metric_name, arr, scale in col_arrays:
            transposed[metric_name] = _nearest_rank_percentiles_array(arr, all_percentiles, scale)
        return PercentileResult.from_transposed(transposed)

    query_sql = (
        f'SELECT {DatabaseColumns.INTER_TOKEN_LATENCIES}, {DatabaseColumns.LATENCY}, '
        f'{DatabaseColumns.FIRST_CHUNK_LATENCY}, {DatabaseColumns.PROMPT_TOKENS}, '
        f'{DatabaseColumns.COMPLETION_TOKENS}, {DatabaseColumns.TIME_PER_OUTPUT_TOKEN}, '
        f'{DatabaseColumns.IS_STREAM} '
        f'FROM result WHERE {DatabaseColumns.SUCCESS}=1'
    )

    # Stream-specific timings require an observed first output.
    # Pure non-stream runs have no stream rows, so fall back to all rows to keep
    # their percentile output unchanged (backward compatible).
    stream_ttft = array.array('d')
    all_ttft = array.array('d')
    stream_tpot = array.array('d')
    all_tpot = array.array('d')
    stream_decode_tps = array.array('d')
    all_decode_tps = array.array('d')
    latencies = array.array('d')
    input_tokens = array.array('d')
    output_tokens = array.array('d')
    output_throughput = array.array('d')
    total_throughput = array.array('d')
    itl_all = array.array('d')
    itl_steady = array.array('d') if enable_pd_metrics else None
    pd_first_itls = array.array('d') if enable_pd_metrics else None
    pd_handoff_overheads = array.array('d') if enable_pd_metrics else None

    s_ttft_app = stream_ttft.append
    a_ttft_app = all_ttft.append
    s_tpot_app = stream_tpot.append
    a_tpot_app = all_tpot.append
    s_dec_app = stream_decode_tps.append
    a_dec_app = all_decode_tps.append
    lat_app = latencies.append
    pt_app = input_tokens.append
    ct_app = output_tokens.append
    ot_app = output_throughput.append
    tt_app = total_throughput.append
    itl_ext = itl_all.extend
    if enable_pd_metrics:
        steady_ext = itl_steady.extend
        first_app = pd_first_itls.append
        ovh_app = pd_handoff_overheads.append

    n_stream_rows = 0

    with closing(sqlite3.connect(result_db_path)) as con:
        rows_iter = con.execute(query_sql)
        if enable_pd_metrics:
            for itl_raw, lat, fcl, pt, ct, tpot, is_stream in rows_iter:
                lat_app(lat)
                pt_app(pt)
                ct_app(ct)
                if lat is not None and lat > 0:
                    ot_app(ct / lat)
                    tt_app((pt + ct) / lat)

                if is_stream:
                    n_stream_rows = 1
                    if fcl is not None:
                        s_ttft_app(fcl)
                        if tpot is not None and tpot > 0:
                            s_tpot_app(tpot)
                            s_dec_app(1.0 / tpot)
                else:
                    if fcl is not None:
                        a_ttft_app(fcl)
                    if tpot is not None:
                        a_tpot_app(tpot)
                        if tpot > 0:
                            a_dec_app(1.0 / tpot)

                if itl_raw and itl_raw != '[]':
                    try:
                        itl = loads(itl_raw)
                    except (json.JSONDecodeError, TypeError) as e:
                        logger.error(f'Error parsing inter token latencies: {e}')
                        continue
                    if itl:
                        first = itl[0]
                        first_app(first)
                        if len(itl) > 1:
                            steady = itl[1:]
                            steady_ext(steady)
                            diff = first - _median_inplace(steady)
                            ovh_app(diff if diff > 0.0 else 0.0)
        else:
            for itl_raw, lat, fcl, pt, ct, tpot, is_stream in rows_iter:
                lat_app(lat)
                pt_app(pt)
                ct_app(ct)
                if lat is not None and lat > 0:
                    ot_app(ct / lat)
                    tt_app((pt + ct) / lat)

                if is_stream:
                    n_stream_rows = 1
                    if fcl is not None:
                        s_ttft_app(fcl)
                        if tpot is not None and tpot > 0:
                            s_tpot_app(tpot)
                            s_dec_app(1.0 / tpot)
                else:
                    if fcl is not None:
                        a_ttft_app(fcl)
                    if tpot is not None:
                        a_tpot_app(tpot)
                        if tpot > 0:
                            a_dec_app(1.0 / tpot)

                if itl_raw and itl_raw != '[]':
                    try:
                        itl = loads(itl_raw)
                    except (json.JSONDecodeError, TypeError) as e:
                        logger.error(f'Error parsing inter token latencies: {e}')
                        continue
                    if itl:
                        itl_ext(itl)

    use_stream = n_stream_rows > 0
    ttft_arr = stream_ttft if use_stream else all_ttft
    tpot_arr = stream_tpot if use_stream else all_tpot
    decode_tps_arr = stream_decode_tps if use_stream else all_decode_tps

    transposed = {PercentileMetrics.PERCENTILES: _DEFAULT_PERCENTILE_LABELS}
    if len(ttft_arr):
        transposed[PercentileMetrics.TTFT] = _nearest_rank_percentiles_array(ttft_arr, all_percentiles, 1000.0)
    if enable_pd_metrics:
        if itl_steady:
            transposed[PercentileMetrics.STEADY_ITL] = _nearest_rank_percentiles_array(
                itl_steady, all_percentiles, 1000.0
            )
            if pd_first_itls:
                # Reuse the steady-ITL buffer by folding first-chunk latencies back in
                # to compute all-ITL percentiles without holding two full ITL buffers.
                itl_steady.extend(pd_first_itls)
                transposed[PercentileMetrics.ITL] = _nearest_rank_percentiles_array(itl_steady, all_percentiles, 1000.0)
            else:
                transposed[PercentileMetrics.ITL] = _EMPTY_PERCENTILE_ROW.copy()
        elif pd_first_itls:
            transposed[PercentileMetrics.ITL] = _nearest_rank_percentiles_array(pd_first_itls, all_percentiles, 1000.0)
        else:
            transposed[PercentileMetrics.ITL] = _EMPTY_PERCENTILE_ROW.copy()
        if pd_first_itls:
            transposed[PercentileMetrics.PD_HANDOFF_LATENCY] = _nearest_rank_percentiles_array(
                pd_first_itls, all_percentiles, 1000.0
            )
        if pd_handoff_overheads:
            transposed[PercentileMetrics.PD_HANDOFF_OVERHEAD] = _nearest_rank_percentiles_array(
                pd_handoff_overheads, all_percentiles, 1000.0
            )
    else:
        transposed[PercentileMetrics.ITL] = _nearest_rank_percentiles_array(itl_all, all_percentiles, 1000.0)

    transposed[PercentileMetrics.TPOT] = _nearest_rank_percentiles_array(tpot_arr, all_percentiles, 1000.0)
    transposed[PercentileMetrics.DECODE_THROUGHPUT] = _nearest_rank_percentiles_array(
        decode_tps_arr, all_percentiles, 1.0
    )
    transposed[PercentileMetrics.LATENCY] = _nearest_rank_percentiles_array(latencies, all_percentiles, 1.0)
    transposed[PercentileMetrics.INPUT_TOKENS] = _nearest_rank_percentiles_array(input_tokens, all_percentiles, 1.0)
    transposed[PercentileMetrics.OUTPUT_TOKENS] = _nearest_rank_percentiles_array(output_tokens, all_percentiles, 1.0)
    transposed[PercentileMetrics.OUTPUT_THROUGHPUT] = _nearest_rank_percentiles_array(
        output_throughput, all_percentiles, 1.0
    )
    transposed[PercentileMetrics.TOTAL_THROUGHPUT] = _nearest_rank_percentiles_array(
        total_throughput, all_percentiles, 1.0
    )

    return PercentileResult.from_transposed(transposed)


def summary_result(
    args: Arguments,
    metrics: BenchmarkMetrics,
    result_db_path: str,
    trace_summary: 'TraceLevelSummary' = None,
    workload_timeline: 'WorkloadTimeline' = None,
) -> Tuple['BenchmarkSummary', 'PercentileResult', Optional['TraceLevelSummary'], Optional['WorkloadThroughput']]:
    result_path = os.path.dirname(result_db_path)
    write_json_file(args.to_dict(), os.path.join(result_path, 'benchmark_args.json'))

    # Build BenchmarkSummary from the legacy create_message dict
    raw_metrics_dict = metrics.create_message(api_type=args.api, enable_pd_metrics=args.enable_pd_metrics)
    summary = BenchmarkSummary.from_dict(raw_metrics_dict)
    write_json_file(summary.to_dict(), os.path.join(result_path, 'benchmark_summary.json'))

    # Print summary in a table
    logger.info('\nBenchmarking summary:\n' + summary.to_table())

    # Get percentile results
    percentile_result = get_percentile_results(
        result_db_path,
        api_type=args.api,
        enable_pd_metrics=args.enable_pd_metrics,
    )
    if percentile_result.rows:
        write_json_file(percentile_result.to_list(), os.path.join(result_path, 'benchmark_percentile.json'))
        # Print percentile results in a table (transposed: rows=metrics, cols=percentiles)
        table = percentile_result.to_table()
        logger.info('\nPercentile results:\n' + table)

    # Per-trace summary (multi-turn only).  Skip entirely when no traces were
    # observed so single-turn output stays unchanged.
    if trace_summary is not None and not trace_summary.is_empty():
        write_json_file(trace_summary.to_dict(), os.path.join(result_path, 'trace_summary.json'))
        logger.info(f'\nPer-trace summary ({trace_summary.n_traces} traces):\n' + trace_summary.to_table())

    # Workload-level throughput (Overall / Last-window / Steady-state) plus the
    # raw cumulative-token timeline.  Surfaced for all runs - single-turn
    # benchmarks also benefit from steady-state throughput numbers.
    throughput: Optional[WorkloadThroughput] = None
    if workload_timeline is not None and workload_timeline.n_points > 0:
        candidate = workload_timeline.to_summary()
        if not candidate.is_empty():
            throughput = candidate
            write_json_file(throughput.to_dict(), os.path.join(result_path, 'workload_throughput.json'))
            write_json_file(workload_timeline.to_raw_points_dict(), os.path.join(result_path, 'workload_timeline.json'))
            logger.info(f'\nWorkload throughput ({throughput.n_samples} samples):\n' + throughput.to_table())

    if args.dataset.startswith('speed_benchmark'):
        speed_benchmark_result(result_db_path)

    logger.info(f'Save the summary to: {result_path}')

    # Return trace_summary / throughput so the rich-display layer can render
    # them next to the per-concurrency tables.  None whenever the data was
    # unavailable (single-turn for trace_summary, all-failed run for throughput).
    return summary, percentile_result, trace_summary, throughput


def speed_benchmark_result(result_db_path: str):
    query_sql = f"""
        SELECT
            {DatabaseColumns.PROMPT_TOKENS},
            ROUND(AVG({DatabaseColumns.COMPLETION_TOKENS} / {DatabaseColumns.LATENCY}), 2) AS avg_completion_token_per_second,
            ROUND(AVG({DatabaseColumns.MAX_GPU_MEMORY_COST}), 2)
        FROM
            result
        WHERE
            {DatabaseColumns.SUCCESS} = 1 AND {DatabaseColumns.LATENCY} > 0
        GROUP BY
            {DatabaseColumns.PROMPT_TOKENS}
    """  # noqa: E501

    with closing(sqlite3.connect(result_db_path)) as con:
        cursor = con.cursor()
        cursor.execute(query_sql)
        rows = cursor.fetchall()

    # Prepare data for tabulation
    headers = ['Prompt Tokens', 'Speed(tokens/s)', 'GPU Memory(GB)']
    data = [dict(zip(headers, row)) for row in rows]

    # Print results in a table
    table = tabulate(data, headers='keys', tablefmt='simple_grid')
    logger.info('\nSpeed Benchmark Results:\n' + table)

    # Write results to JSON file
    result_path = os.path.dirname(result_db_path)
    write_json_file(data, os.path.join(result_path, 'speed_benchmark.json'))


def average_results(results_list: List[Dict]) -> Dict:
    """Average a list of per-run result dicts.

    Each element may be either:
    - A legacy dict ``{'metrics': BenchmarkSummary | dict, 'percentiles': PercentileResult | dict}``
    - Directly a ``{'metrics': ..., 'percentiles': ...}`` dict from ``run_one_benchmark``

    Returns a dict in the same format, with values averaged.
    """
    if not results_list:
        return {}

    avg_metrics: Dict = {}
    metric_dicts = []
    percentiles = []
    for result in results_list:
        metrics = result.get('metrics', result.get('summary')) or {}
        if isinstance(metrics, BenchmarkSummary):
            metrics = metrics.model_dump(by_alias=True, exclude_unset=True)
        metric_dicts.append(metrics)
        if metrics.get(Metrics.SUCCEED_REQUESTS) == 0:
            continue
        table = result.get('percentiles') or {}
        percentiles.append(table if isinstance(table, PercentileResult) else PercentileResult.from_transposed(table))

    for k in metric_dicts[0]:
        vals = [d.get(k, 0) for d in metric_dicts]
        vals = [v for v in vals if isinstance(v, (int, float))]
        if vals:
            avg_metrics[k] = sum(vals) / len(vals)

    return {'metrics': avg_metrics, 'percentiles': PercentileResult.average(percentiles).to_columns()}
