import asyncio
import json
import sqlite3
from typing import TYPE_CHECKING, Tuple

from tqdm import tqdm as tqdm_std

from evalscope.constants import HEARTBEAT_INTERVAL_SEC
from evalscope.perf.arguments import Arguments
from evalscope.perf.core.http_client import test_connection
from evalscope.perf.core.trace_router import TraceRouter
from evalscope.perf.utils.benchmark_util import Metrics, MetricsAccumulator
from evalscope.perf.utils.db_util import create_result_table, get_result_db_path, insert_benchmark_data
from evalscope.perf.utils.handler import exception_handler
from evalscope.perf.utils.log_utils import maybe_log_to_visualizer
from evalscope.perf.utils.trace_metrics import TraceAccumulator, TraceLevelSummary
from evalscope.perf.utils.workload_timeline import WorkloadTimeline
from evalscope.utils.logger import get_logger
from evalscope.utils.tqdm_utils import TqdmLogging as tqdm

if TYPE_CHECKING:
    from evalscope.perf.plugin.api.base import ApiPluginBase

logger = get_logger()


@exception_handler
async def statistic_benchmark_metric(
    benchmark_data_queue: asyncio.Queue,
    args: Arguments,
    api_plugin: 'ApiPluginBase | TraceRouter',
    completed_event: asyncio.Event,
) -> Tuple['MetricsAccumulator', 'TraceLevelSummary', 'WorkloadTimeline', str]:
    """Consume benchmark results from the queue, update metrics, and persist to DB.

    Args:
        benchmark_data_queue: Queue populated by request workers.
        args: Benchmark configuration.
        api_plugin: API plugin used to finalise token counts.
        completed_event: Per-benchmark signal indicating that production has finished.

    Returns:
        Tuple of ``(metrics_accumulator_result, trace_level_summary, workload_timeline, result_db_path)``.
        ``trace_level_summary`` is empty for single-turn runs (no ``trace_id``);
        ``workload_timeline`` always accumulates regardless of mode, callers
        may inspect ``n_points`` before rendering downstream tables.
    """
    accumulator = MetricsAccumulator(
        concurrency=args.parallel,
        rate=args.rate,
        enable_pd_metrics=args.enable_pd_metrics,
        device_count=args.device_count,
    )
    trace_acc = TraceAccumulator()
    workload_timeline = WorkloadTimeline()
    result_db_path = get_result_db_path(args)
    warmup_count = args.warmup_count

    # Stream inserts to DB to avoid accumulating all results in memory.
    commit_every = args.db_commit_interval
    processed_since_commit = 0
    queue_limit = benchmark_data_queue.maxsize
    half_queue_limit = queue_limit // 2 if queue_limit else 0
    is_trace_router = isinstance(api_plugin, TraceRouter)
    enable_pd_metrics = args.enable_pd_metrics
    has_visualizer = bool(args.visualizer)
    log_every = args.log_every_n_query
    queue_get_nowait = benchmark_data_queue.get_nowait
    queue_task_done = benchmark_data_queue.task_done

    con = sqlite3.connect(result_db_path, check_same_thread=False)
    try:
        con.execute('PRAGMA journal_mode=WAL')
        con.execute('PRAGMA synchronous=NORMAL')
        cursor = con.cursor()
        create_result_table(cursor)
        if args.exclude_warmup_overlap:
            create_result_table(cursor, table='transition')
        transition_count = 0

        cur_run_name = (
            f'rate_{args.rate}_number_{args.number}'
            if args.open_loop
            else f'parallel_{args.parallel}_number_{args.number}'
        )

        # Warmup bar
        _warmup_pbar = None
        if warmup_count > 0:
            _warmup_pbar = tqdm_std(
                desc=f'Warmup[{cur_run_name}]',
                total=warmup_count,
            )

        with tqdm(
            desc=f'Processing[{cur_run_name}]',
            total=args.number,
            logger=logger,
            log_interval=HEARTBEAT_INTERVAL_SEC,
            track_progress=True,
        ) as pbar:
            while not (completed_event.is_set() and benchmark_data_queue.empty()):
                if benchmark_data_queue.empty():
                    try:
                        benchmark_data = await asyncio.wait_for(benchmark_data_queue.get(), timeout=0.1)
                    except asyncio.TimeoutError:
                        continue
                else:
                    benchmark_data = queue_get_nowait()

                # Yield when the queue is unbounded or at most half full so a burst of
                # results does not starve the event loop that timestamps in-flight requests.
                # Catch up without yielding when the queue fills so producers are not blocked.
                if not queue_limit or benchmark_data_queue.qsize() <= half_queue_limit:
                    await asyncio.sleep(0)

                if benchmark_data.is_warmup:
                    queue_task_done()
                    # Multi-turn: only count last turn per conversation.
                    if not benchmark_data.is_last_turn and benchmark_data.input_num_turns > 0:
                        continue
                    if _warmup_pbar:
                        _warmup_pbar.update(1)
                        # Closed-loop hands the concurrency slots over to the
                        # measured portion before the trailing warmup responses
                        # arrive, so warmup and measured items interleave here.
                        # Close on the completion count instead of on the first
                        # measured item, otherwise the remaining warmup updates
                        # would be dropped and the bar left unfinished.
                        if _warmup_pbar.n >= warmup_count:
                            _warmup_pbar.close()
                            _warmup_pbar = None
                    continue

                plugin = api_plugin.plugins[benchmark_data.api] if is_trace_router else api_plugin
                if benchmark_data.is_transition:
                    if benchmark_data.success:
                        benchmark_data.finalize(plugin, enable_pd_metrics=enable_pd_metrics)
                    insert_benchmark_data(cursor, benchmark_data, table='transition')
                    transition_count += 1
                    processed_since_commit += 1
                    if processed_since_commit >= commit_every:
                        await asyncio.to_thread(con.commit)
                        processed_since_commit = 0
                    queue_task_done()
                    continue

                # Update accumulator and write to DB immediately.
                accumulator.update(benchmark_data, plugin)
                # Feed the per-trace accumulator *after* MetricsAccumulator.update
                # so finalize() has populated prompt/completion tokens (idempotent).
                # Single-turn items (trace_id is None) are silently skipped inside.
                trace_acc.feed(benchmark_data)
                # Workload timeline tracks cumulative tokens vs time for the
                # Overall / Last-window / Steady-state throughput breakdown.
                workload_timeline.feed(benchmark_data)
                insert_benchmark_data(cursor, benchmark_data)
                processed_since_commit += 1
                if processed_since_commit >= commit_every:
                    await asyncio.to_thread(con.commit)
                    processed_since_commit = 0

                # Snapshot metrics and ship them to the visualizer off the event
                # loop.  Skipped entirely when no visualizer is configured (the
                # default): building the message for every request would be
                # pure per-request overhead.
                if has_visualizer:
                    message = accumulator.to_result().create_message(
                        api_type=args.api,
                        enable_pd_metrics=enable_pd_metrics,
                    )
                    await asyncio.to_thread(maybe_log_to_visualizer, args, message)

                if accumulator.n_total % log_every == 0:
                    message = accumulator.to_result().create_message(
                        api_type=args.api,
                        enable_pd_metrics=enable_pd_metrics,
                    )
                    msg = json.dumps(message, ensure_ascii=False, indent=2)
                    logger.info(msg)

                queue_task_done()
                # In multi-turn mode each conversation produces multiple turns;
                # advance the progress bar only once per conversation (on the
                # last turn).  In single-turn mode is_last_turn is always False,
                # so we fall back to updating on every item.
                if not benchmark_data.is_last_turn and benchmark_data.input_num_turns > 0:
                    continue
                pbar.update(1)

        # Safety net: close the warmup bar if some warmup responses never
        # arrived (e.g. the run was cut short), so it does not linger.
        if _warmup_pbar:
            _warmup_pbar.close()
            _warmup_pbar = None

        await asyncio.to_thread(con.commit)
        if args.exclude_warmup_overlap:
            logger.info(f'Recorded {transition_count} excluded requests in the transition table.')
    except BaseException:
        con.rollback()
        raise
    finally:
        con.close()

    result = accumulator.to_result()
    accumulator.log_cache_coverage_warning()
    return result, trace_acc.to_summary(), workload_timeline, result_db_path


@exception_handler
async def connect_test(args: Arguments, api_plugin: 'ApiPluginBase') -> None:
    """Perform a connection test unless disabled or not applicable.

    Raises:
        TimeoutError: If the test connection fails.
    """
    if Metrics.is_input_only(args.api):
        return

    if args.no_test_connection:
        return

    if not await test_connection(args, api_plugin):
        raise TimeoutError('Test connection failed')
