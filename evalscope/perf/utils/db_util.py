import base64
import json
import math
import os
import pickle
import re
import sqlite3
from statistics import median
from typing import Dict, List, Literal, Optional, Tuple

from tabulate import tabulate

from evalscope.perf.arguments import Arguments
from evalscope.perf.utils.benchmark_util import BenchmarkData, BenchmarkMetrics
from evalscope.perf.utils.perf_constants import Metrics, PercentileMetrics
from evalscope.perf.utils.perf_models import BenchmarkSummary, PercentileResult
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
    IS_STREAM = 'is_stream'
    REASONING_TOKENS = 'reasoning_tokens'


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
                      {DatabaseColumns.REASONING_TOKENS} INTEGER
                   )"""
    )
    _ensure_column(cursor, table, DatabaseColumns.REASONING_TOKENS, 'INTEGER')


def _ensure_column(cursor: sqlite3.Cursor, table: str, column: str, decl: str) -> None:
    """Add *column* to *table* when missing (databases created by older versions)."""
    cursor.execute(f'PRAGMA table_info({table})')
    if column not in {row[1] for row in cursor.fetchall()}:
        cursor.execute(f'ALTER TABLE {table} ADD COLUMN {column} {decl}')


def insert_benchmark_data(
    cursor: sqlite3.Cursor, benchmark_data: BenchmarkData, *, table: Literal['result', 'transition'] = 'result'
) -> None:
    if table not in ('result', 'transition'):
        raise ValueError(f'Unsupported benchmark table: {table}')
    request = benchmark_data.request
    inter_token_latencies = json.dumps(benchmark_data.inter_chunk_latency)
    response_messages = encode_data(benchmark_data.response_messages)

    # Columns common to both success and failure cases
    common_columns = (
        request,
        benchmark_data.start_time,
        inter_token_latencies,
        benchmark_data.success,
        response_messages,
        benchmark_data.completed_time,
        benchmark_data.request_id,
        int(benchmark_data.is_stream),
    )

    if benchmark_data.success:
        additional_columns = (
            benchmark_data.query_latency,
            benchmark_data.first_chunk_latency,
            benchmark_data.prompt_tokens,
            benchmark_data.completion_tokens,
            benchmark_data.max_gpu_memory_cost,
            benchmark_data.time_per_output_token,
            benchmark_data.reasoning_tokens,
        )
        query = f"""INSERT INTO {table}(
                      {DatabaseColumns.REQUEST}, {DatabaseColumns.START_TIME}, {DatabaseColumns.INTER_TOKEN_LATENCIES},
                      {DatabaseColumns.SUCCESS}, {DatabaseColumns.RESPONSE_MESSAGES}, {DatabaseColumns.COMPLETED_TIME},
                      {DatabaseColumns.REQUEST_ID}, {DatabaseColumns.IS_STREAM},
                      {DatabaseColumns.LATENCY}, {DatabaseColumns.FIRST_CHUNK_LATENCY}, {DatabaseColumns.PROMPT_TOKENS},
                      {DatabaseColumns.COMPLETION_TOKENS}, {DatabaseColumns.MAX_GPU_MEMORY_COST},
                      {DatabaseColumns.TIME_PER_OUTPUT_TOKEN}, {DatabaseColumns.REASONING_TOKENS}
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"""
        cursor.execute(query, common_columns + additional_columns)
    else:
        query = f"""INSERT INTO {table}(
                      {DatabaseColumns.REQUEST}, {DatabaseColumns.START_TIME}, {DatabaseColumns.INTER_TOKEN_LATENCIES},
                      {DatabaseColumns.SUCCESS}, {DatabaseColumns.RESPONSE_MESSAGES}, {DatabaseColumns.COMPLETED_TIME},
                      {DatabaseColumns.REQUEST_ID}, {DatabaseColumns.IS_STREAM}
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"""
        cursor.execute(query, common_columns)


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


def calculate_percentiles(data: List[float], percentiles: List[int]) -> Dict[int, float]:
    """
    Calculate the percentiles for a specific list of data.

    :param data: List of values for a specific metric.
    :param percentiles: List of percentiles to calculate.
    :return: Dictionary of calculated percentiles.
    """
    results = {}
    n_success_queries = len(data)
    data.sort()
    for percentile in percentiles:
        try:
            if percentile >= 100:
                value = data[-1] if data else float('nan')
            else:
                # Nearest-rank method: the p-th percentile is the value at rank
                # ceil(p/100 * n) (1-based), i.e. index ceil(p/100 * n) - 1.
                idx = max(0, math.ceil(n_success_queries * percentile / 100) - 1)
                value = data[idx]
            results[percentile] = round(value, 4) if value is not None else float('nan')
        except IndexError:
            results[percentile] = float('nan')
    return results


def get_percentile_results(
    result_db_path: str,
    api_type: str = None,
    enable_pd_metrics: bool = False,
) -> PercentileResult:
    """
    Compute and return quantiles for various metrics from the database results.

    :param result_db_path: Path to the SQLite database file.
    :param api_type: The API type (e.g., 'openai', 'openai_embedding', 'openai_rerank').
    :return: :class:`~evalscope.perf.utils.perf_models.PercentileResult` instance.
    """
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]

    with sqlite3.connect(result_db_path) as con:
        cursor = con.cursor()
        # Reports produced before reasoning_tokens existed lack the column; keep
        # loading them (the metric is simply absent from those summaries).
        cursor.execute('PRAGMA table_info(result)')
        existing_columns = {row[1] for row in cursor.fetchall()}
        has_reasoning = DatabaseColumns.REASONING_TOKENS in existing_columns
        select_columns = [
            DatabaseColumns.START_TIME,
            DatabaseColumns.INTER_TOKEN_LATENCIES,
            DatabaseColumns.SUCCESS,
            DatabaseColumns.COMPLETED_TIME,
            DatabaseColumns.LATENCY,
            DatabaseColumns.FIRST_CHUNK_LATENCY,
            DatabaseColumns.PROMPT_TOKENS,
            DatabaseColumns.COMPLETION_TOKENS,
            DatabaseColumns.TIME_PER_OUTPUT_TOKEN,
            DatabaseColumns.IS_STREAM,
        ]
        if has_reasoning:
            select_columns.append(DatabaseColumns.REASONING_TOKENS)
        query_sql = f"""SELECT {', '.join(select_columns)}
                    FROM result WHERE {DatabaseColumns.SUCCESS}=1"""
        cursor.execute(query_sql)
        columns = [description[0] for description in cursor.description]
        rows = cursor.fetchall()

    # Create column index mapping
    col_indices = {col: idx for idx, col in enumerate(columns)}

    # Stream-only subset for metrics that lack valid values on non-stream requests.
    # Pure non-stream runs have no stream rows, so fall back to all rows to keep
    # their percentile output unchanged (backward compatible).
    stream_rows = [r for r in rows if r[col_indices[DatabaseColumns.IS_STREAM]]]
    streaming_rows = stream_rows if stream_rows else rows

    is_embedding_rerank = Metrics.is_input_only(api_type)

    if is_embedding_rerank:
        # For embedding/rerank models, show relevant metrics only
        metrics = {
            PercentileMetrics.LATENCY: [row[col_indices[DatabaseColumns.LATENCY]] for row in rows],
            PercentileMetrics.INPUT_TOKENS: [row[col_indices[DatabaseColumns.PROMPT_TOKENS]] for row in rows],
            PercentileMetrics.INPUT_THROUGHPUT: [
                (row[col_indices[DatabaseColumns.PROMPT_TOKENS]] / row[col_indices[DatabaseColumns.LATENCY]])
                if row[col_indices[DatabaseColumns.LATENCY]] > 0
                else float('nan')
                for row in rows
            ],
        }
    else:
        # For LLM models, show all metrics
        # Prepare data for each metric.
        # ITL over all rows: non-stream rows carry empty ITL, so no bucketing needed.
        inter_token_latencies_all = []
        steady_inter_token_latencies_all = [] if enable_pd_metrics else None
        pd_handoff_latencies = [] if enable_pd_metrics else None
        pd_handoff_overheads = [] if enable_pd_metrics else None
        for row in rows:
            try:
                itl = json.loads(row[col_indices[DatabaseColumns.INTER_TOKEN_LATENCIES]]) or []
                inter_token_latencies_all.extend(itl)
                if enable_pd_metrics:
                    if len(itl) > 1:
                        steady_inter_token_latencies_all.extend(itl[1:])
                    if itl:
                        pd_handoff_latencies.append(itl[0])
                    if len(itl) > 1:
                        pd_handoff_overheads.append(max(0.0, itl[0] - median(itl[1:])))
            except (json.JSONDecodeError, TypeError) as e:
                logger.error(f'Error parsing inter token latencies: {e}')

        metrics = {
            # Stream-only; pure non-stream runs fall back to all rows (streaming_rows)
            PercentileMetrics.TTFT: [
                row[col_indices[DatabaseColumns.FIRST_CHUNK_LATENCY]] * 1000 for row in streaming_rows
            ],
            PercentileMetrics.ITL: [v * 1000 for v in inter_token_latencies_all],
            # Streamed replies without a decode phase (one token) have no TPOT; they
            # are left out like in Decode throughput. Pure non-stream runs keep 0.
            PercentileMetrics.TPOT: [
                row[col_indices[DatabaseColumns.TIME_PER_OUTPUT_TOKEN]] * 1000
                if row[col_indices[DatabaseColumns.TIME_PER_OUTPUT_TOKEN]] > 0 or not stream_rows
                else float('nan')
                for row in streaming_rows
            ],
            PercentileMetrics.DECODE_THROUGHPUT: [
                (1.0 / row[col_indices[DatabaseColumns.TIME_PER_OUTPUT_TOKEN]])
                if row[col_indices[DatabaseColumns.TIME_PER_OUTPUT_TOKEN]] > 0
                else float('nan')
                for row in streaming_rows
            ],
            # Generic (all success rows)
            PercentileMetrics.LATENCY: [row[col_indices[DatabaseColumns.LATENCY]] for row in rows],
            PercentileMetrics.INPUT_TOKENS: [row[col_indices[DatabaseColumns.PROMPT_TOKENS]] for row in rows],
            PercentileMetrics.OUTPUT_TOKENS: [row[col_indices[DatabaseColumns.COMPLETION_TOKENS]] for row in rows],
            PercentileMetrics.OUTPUT_THROUGHPUT: [
                (row[col_indices[DatabaseColumns.COMPLETION_TOKENS]] / row[col_indices[DatabaseColumns.LATENCY]])
                if row[col_indices[DatabaseColumns.LATENCY]] > 0
                else float('nan')
                for row in rows
            ],
            PercentileMetrics.TOTAL_THROUGHPUT: [
                (
                    (
                        row[col_indices[DatabaseColumns.PROMPT_TOKENS]]
                        + row[col_indices[DatabaseColumns.COMPLETION_TOKENS]]
                    )
                    / row[col_indices[DatabaseColumns.LATENCY]]
                )
                if row[col_indices[DatabaseColumns.LATENCY]] > 0
                else float('nan')
                for row in rows
            ],
        }
        if has_reasoning:
            # Reasoning tokens: only rows that actually reported the field enter
            # the percentile table (missing = unknown, not zero).
            metrics[PercentileMetrics.REASONING_TOKENS] = [
                row[col_indices[DatabaseColumns.REASONING_TOKENS]]
                for row in rows
                if row[col_indices[DatabaseColumns.REASONING_TOKENS]] is not None
            ]
        if steady_inter_token_latencies_all:
            metrics[PercentileMetrics.STEADY_ITL] = [v * 1000 for v in steady_inter_token_latencies_all]
        if pd_handoff_latencies:
            metrics[PercentileMetrics.PD_HANDOFF_LATENCY] = [v * 1000 for v in pd_handoff_latencies]
        if pd_handoff_overheads:
            metrics[PercentileMetrics.PD_HANDOFF_OVERHEAD] = [v * 1000 for v in pd_handoff_overheads]

    # Calculate percentiles for each metric and build transposed dict.
    # Percentile 0 maps to the sorted minimum, surfaced as the 'min' row so
    # best-case latency can be read alongside 'max' and the p99 tail.
    percentile_labels = ['min'] + [f'{p}%' for p in percentiles] + ['max']
    all_percentiles = [0] + percentiles + [100]
    transposed: Dict[str, list] = {PercentileMetrics.PERCENTILES: percentile_labels}
    for metric_name, data in metrics.items():
        # NaN marks a sample with no value (e.g. Decode (tok/s) for a reply with no decode phase).
        # Leave it out: sort() can't order NaN, which would scramble every percentile of the column.
        data = [v for v in data if not (isinstance(v, float) and math.isnan(v))]
        if not data:
            # No usable sample for this metric (e.g. no request reported reasoning
            # tokens) — skip the column entirely instead of emitting all-NaN.
            continue
        metric_percentiles = calculate_percentiles(data, all_percentiles)
        transposed[metric_name] = [metric_percentiles[p] for p in all_percentiles]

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

    with sqlite3.connect(result_db_path) as con:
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


def average_results(results_list: List[Dict]):
    """Average a list of per-run result dicts.

    Each element may be either:
    - A legacy dict ``{'metrics': BenchmarkSummary | dict, 'percentiles': PercentileResult | dict}``
    - Directly a ``{'metrics': ..., 'percentiles': ...}`` dict from ``run_one_benchmark``

    Returns a dict in the same format, with values averaged.
    """
    if not results_list:
        return {}

    # Normalise entries: unwrap BenchmarkSummary / PercentileResult to dicts if needed
    def _to_metrics_dict(m):
        if isinstance(m, BenchmarkSummary):
            return m.to_dict()
        return dict(m) if m else {}

    def _to_perc_columns(p):
        if isinstance(p, PercentileResult):
            return p.to_columns()
        return dict(p) if p else {}

    avg_metrics: Dict = {}
    avg_perc: Dict = {}

    # --- Metrics averaging ---
    metric_dicts = [_to_metrics_dict(r.get('metrics', r.get('summary', {}))) for r in results_list]
    metric_keys = metric_dicts[0].keys() if metric_dicts else []
    # Metrics where a missing value means unknown (never zero): a run whose
    # provider never reported the field omits the keys entirely, and filling
    # with 0 would bias the average. Other optional metrics deliberately keep
    # the zero-fill averaging contract (cf. sla_run.py, which special-cases
    # only Avg TPOT).
    unknown_when_absent = {
        Metrics.TOTAL_REASONING_TOKENS,
        Metrics.AVERAGE_REASONING_TOKENS_PER_REQUEST,
        Metrics.REASONING_REQUEST_COVERAGE_PERCENT,
    }
    for k in metric_keys:
        if k in unknown_when_absent and any(k not in d for d in metric_dicts):
            continue
        vals = [d.get(k, 0) for d in metric_dicts]
        vals = [v for v in vals if isinstance(v, (int, float))]
        if vals:
            avg_metrics[k] = sum(vals) / len(vals)

    # --- Percentile averaging ---
    first_perc_raw = results_list[0].get('percentiles', {})
    if first_perc_raw:
        perc_col_dicts = [_to_perc_columns(r.get('percentiles', {})) for r in results_list]
        for k in perc_col_dicts[0].keys():
            if k == PercentileMetrics.PERCENTILES:
                avg_perc[k] = perc_col_dicts[0][k]
                continue
            # Reasoning tokens: a run that never reported the field omits the
            # column; skip instead of zero-filling (missing = unknown).
            if k == PercentileMetrics.REASONING_TOKENS and any(k not in d for d in perc_col_dicts):
                continue
            lists = [d.get(k, []) for d in perc_col_dicts]
            avg_list = []
            if lists and lists[0]:
                length = len(lists[0])
                for i in range(length):
                    col_vals = []
                    for lst in lists:
                        if i < len(lst) and isinstance(lst[i], (int, float)):
                            col_vals.append(lst[i])
                    avg_list.append(sum(col_vals) / len(col_vals) if col_vals else 0)
            avg_perc[k] = avg_list

    return {'metrics': avg_metrics, 'percentiles': avg_perc}
