import asyncio
import copy
import os
import platform
import sys
import threading
import time
from argparse import Namespace
from typing import Optional

from evalscope.constants import HEARTBEAT_INTERVAL_SEC
from evalscope.utils.asyncio_runtime import shutdown_event_loop
from evalscope.utils.logger import configure_logging, get_logger
from evalscope.utils.model_utils import seed_everything
from evalscope.utils.tqdm_utils import TqdmLogging as tqdm
from evalscope.utils.tqdm_utils import make_tracker
from evalscope.utils.uri_utils import sanitize_endpoint

from .arguments import Arguments, parse_args
from .benchmark import run_benchmark
from .multi_turn_benchmark import run_multi_turn_benchmark
from .sla.sla_run import run_sla_auto_tune
from .utils.db_util import get_output_path
from .utils.handler import (
    PerfBenchmarkInterrupted,
    ShutdownSignalState,
    add_signal_handlers,
    install_uvloop_if_available,
)
from .utils.local_server import start_app
from .utils.log_utils import init_visualizer
from .utils.report.generate_report import gen_perf_html_report
from .utils.rich_display import print_summary

logger = get_logger()

_HIGH_CONCURRENCY_WARNING_THRESHOLD = 32


def _warn_if_python_below_312_high_concurrency(args: Arguments) -> None:
    """Warn when high-concurrency perf runs on Python < 3.12 without asyncio eager_start."""
    if sys.version_info >= (3, 12):
        return

    high_concurrency = False
    if args.open_loop:
        rates = args.rate if isinstance(args.rate, list) else [args.rate]
        high_concurrency = any(r is not None and r >= _HIGH_CONCURRENCY_WARNING_THRESHOLD for r in rates)
    elif args.sla_auto_tune:
        if args.sla_variable == 'parallel':
            high_concurrency = args.sla_upper_bound >= _HIGH_CONCURRENCY_WARNING_THRESHOLD
        else:
            fixed_parallel = args.sla_fixed_parallel if args.sla_fixed_parallel is not None else args.sla_upper_bound
            high_concurrency = fixed_parallel >= _HIGH_CONCURRENCY_WARNING_THRESHOLD
    else:
        parallels = args.parallel if isinstance(args.parallel, list) else [args.parallel]
        high_concurrency = any(p is not None and p >= _HIGH_CONCURRENCY_WARNING_THRESHOLD for p in parallels)

    if high_concurrency:
        logger.warning(
            f'Running evalscope perf at high concurrency on Python {sys.version_info[0]}.{sys.version_info[1]} '
            'may inflate TTFT because asyncio lacks eager_start=True before Python 3.12. '
            'Python 3.12+ is recommended for high-concurrency stress testing.'
        )


def run_one_benchmark(args: Arguments, output_path: str = None):
    """Run a single benchmark with given parallel/rate and number settings."""
    if isinstance(args.parallel, list):
        args.parallel = args.parallel[0]
    if isinstance(args.number, list):
        args.number = args.number[0]
    if isinstance(args.rate, list):
        args.rate = args.rate[0]

    logger.info('Starting benchmark with args: ')
    logger.info(args.model_copy(update={'url': sanitize_endpoint(args.url)}))

    if platform.system() == 'Windows':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    else:
        # Try to upgrade to uvloop on POSIX systems for higher-precision
        # ``asyncio.sleep`` / I/O dispatch.  No-op on failure.
        install_uvloop_if_available()

    loop = asyncio.new_event_loop()
    signal_state: Optional[ShutdownSignalState] = None
    # Only add signal handlers in main thread
    if platform.system() != 'Windows' and threading.current_thread() is threading.main_thread():
        try:
            signal_state = add_signal_handlers(loop)
        except ValueError as e:
            logger.warning(f'Cannot add signal handlers (running in non-main thread): {e}')

    try:
        with args.output_context(output_path):
            if args.multi_turn:
                metrics_result, percentile_result, trace_summary, workload_throughput = loop.run_until_complete(
                    run_multi_turn_benchmark(args)
                )
            else:
                metrics_result, percentile_result, trace_summary, workload_throughput = loop.run_until_complete(
                    run_benchmark(args)
                )
    except asyncio.CancelledError:
        if signal_state is None or signal_state.signal_name is None:
            raise
        raise PerfBenchmarkInterrupted(signal_state) from None
    finally:
        shutdown_event_loop(loop)

    # Return unified format; key reflects the sweep dimension.  trace_summary
    # is None for single-turn runs; workload_throughput is None for runs with
    # no successful requests.  Downstream rendering (rich_display) checks for
    # None before drawing the extra tables.
    if args.open_loop:
        key = f'rate_{args.rate}_number_{args.number}'
    else:
        key = f'parallel_{args.parallel}_number_{args.number}'
    return {
        key: {
            'metrics': metrics_result,
            'percentiles': percentile_result,
            'trace_summary': trace_summary,
            'workload_throughput': workload_throughput,
        }
    }


def run_multi_benchmark(args: Arguments, output_path: str = None):
    """Run multiple benchmarks with different parallel/rate and number combinations."""
    results = {}
    number_list = copy.deepcopy(args.number)

    if args.open_loop:
        sweep_attr = 'rate'
        sweep_list = copy.deepcopy(args.rate)
        run_name_fmt = 'rate_{sweep}_number_{number}'
        desc = 'Running[perf-open-loop]'
    else:
        sweep_attr = 'parallel'
        sweep_list = copy.deepcopy(args.parallel)
        run_name_fmt = 'parallel_{sweep}_number_{number}'
        desc = 'Running[perf]'

    total = len(number_list)
    pbar = tqdm(
        enumerate(zip(number_list, sweep_list)),
        total=total,
        desc=desc,
        logger=logger,
        log_interval=HEARTBEAT_INTERVAL_SEC,
    )
    for i, (number, sweep_val) in pbar:
        args.number = number
        setattr(args, sweep_attr, sweep_val)

        cur_run_name = run_name_fmt.format(sweep=sweep_val, number=number)
        cur_output_path = os.path.join(output_path, cur_run_name)
        os.makedirs(cur_output_path, exist_ok=True)

        benchmark_result = run_one_benchmark(args, output_path=cur_output_path)
        results.update(benchmark_result)

        # Auto-advance dataset_offset so the next run starts at a different position
        # in the token vocabulary, preventing KV-cache hits from identical prompts.
        args.dataset_offset += number

        if i < total - 1:
            logger.info(f'Sleeping for {args.sleep_interval} seconds before the next run...')
            time.sleep(args.sleep_interval)

    print_summary(results, args)

    return results


def run_perf_benchmark(args):
    """
    Run performance benchmark with given arguments.

    Args:
        args: Arguments object, dict, or Namespace

    Returns:
        SLA mode returns pressure-keyed benchmark results with tuning details
        available as Python attributes. Other modes return benchmark results in
        the format {parallel_x_number_x: {metrics: ..., percentiles: ...}}.
    """
    # Check if args is a dictionary or Namespace
    if isinstance(args, dict):
        args = Arguments(**args)
    elif isinstance(args, Namespace):
        args = Arguments.from_args(args)

    if args.seed is not None:
        seed_everything(args.seed)

    # Initialize output directory
    output_path = get_output_path(args)
    configure_logging(args.debug, os.path.join(output_path, 'benchmark.log'))
    args.warn_if_min_tokens_ignored()
    _warn_if_python_below_312_high_concurrency(args)
    args.outputs_dir = output_path

    if args.scenario is not None:
        from .scenarios import run_agentx_benchmark

        return run_agentx_benchmark(args, output_path)

    if args.sla_auto_tune:
        results = run_sla_auto_tune(args, run_one_benchmark)
        return results

    # Initialize visualizer
    init_visualizer(args)

    # Initialize local server if needed
    if args.api.startswith('local'):
        #  start local server
        server = threading.Thread(target=start_app, args=(copy.deepcopy(args),), daemon=True)
        server.start()

    total_count = sum(args.number) if isinstance(args.number, list) else args.number
    tracker_ctx = make_tracker(
        args.enable_progress_tracker, work_dir=output_path, pipeline='perf', total_count=total_count
    )

    # Start benchmark
    with tracker_ctx:
        results = run_multi_benchmark(args, output_path=output_path)

    # Generate HTML report

    try:
        report_path = gen_perf_html_report(output_path, results, args)
        if report_path:
            logger.info(f'HTML report generated: {report_path}')
    except Exception as e:
        logger.warning(f'Failed to generate HTML report: {e}')

    return results


if __name__ == '__main__':
    args = Arguments.from_args(parse_args())
    result = run_perf_benchmark(args)
    print(result)
