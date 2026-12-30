import asyncio
import copy
import gc
import os
import platform
import threading
import time
from argparse import Namespace
from itertools import product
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


def _write_perf_html_report(output_path: str, results: dict, args: Arguments) -> None:
    """Write ``perf_report.html``. A report failure must not fail the benchmark."""
    try:
        report_path = gen_perf_html_report(output_path, results, args)
        if report_path:
            logger.info(f'HTML report generated: {report_path}')
    except Exception as e:
        logger.warning(f'Failed to generate HTML report: {e}')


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
    args.validate_prompt_length_sweep()
    results = {}
    # Trace replay distinguishes an omitted limit (all records) from an explicit cap.
    limit_supplied = 'number' in args.model_fields_set
    sweep_attr = 'rate' if args.open_loop else 'parallel'
    sweep_list = getattr(args, sweep_attr)
    desc = 'Running[perf-open-loop]' if args.open_loop else 'Running[perf]'
    prompt_pairs = args.prompt_length_pairs()
    configs = product(zip(args.number, sweep_list), prompt_pairs)
    total = len(args.number) * len(prompt_pairs)
    pbar = tqdm(
        enumerate(configs),
        total=total,
        desc=desc,
        logger=logger,
        log_interval=HEARTBEAT_INTERVAL_SEC,
    )
    for i, ((number, sweep_val), (low, high)) in pbar:
        run_args = args.model_copy(
            update={
                'number': number,
                sweep_attr: sweep_val,
                'min_prompt_length': low,
                'max_prompt_length': high,
            }
        )
        # Trace replay uses all records unless --number was explicitly supplied.
        if not limit_supplied:
            run_args.model_fields_set.discard('number')
        run_name = f'{sweep_attr}_{sweep_val}_number_{number}'
        if len(prompt_pairs) > 1:
            suffix = str(high) if low == high else f'{low}_{high}'
            run_name += f'_prompt_{suffix}'
        cur_output_path = os.path.join(output_path, run_name)
        os.makedirs(cur_output_path, exist_ok=True)
        result = run_one_benchmark(run_args, output_path=cur_output_path)
        if len(prompt_pairs) > 1:
            (results[run_name],) = result.values()
        else:
            results.update(result)

        # Advance the vocabulary offset to avoid KV-cache hits across runs.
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
        Both modes write ``perf_report.html`` when benchmark artifacts are present.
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
    args.outputs_dir = output_path

    if args.scenario is not None:
        from .scenarios import run_agentx_benchmark

        return run_agentx_benchmark(args, output_path)

    if args.sla_auto_tune:
        results = run_sla_auto_tune(args, run_one_benchmark)
        _write_perf_html_report(output_path, results, args)
        return results

    # Initialize visualizer
    init_visualizer(args)

    # Initialize local server if needed
    if args.api.startswith('local'):
        #  start local server
        server = threading.Thread(target=start_app, args=(copy.deepcopy(args),), daemon=True)
        server.start()

    total_count = sum(args.number) if isinstance(args.number, list) else args.number
    total_count *= len(args.prompt_length_pairs())
    tracker_ctx = make_tracker(
        args.enable_progress_tracker, work_dir=output_path, pipeline='perf', total_count=total_count
    )

    # Start benchmark
    with tracker_ctx:
        results = run_multi_benchmark(args, output_path=output_path)

    # Generate HTML report
    _write_perf_html_report(output_path, results, args)

    return results


def run_perf_benchmark_in_own_process(args):
    """Run ``run_perf_benchmark`` in a process that exists only for this benchmark.

    A full garbage collection scans every object the imported libraries hold and
    stops the event loop meanwhile, which adds to the latency of requests in flight.
    Freezing excludes those objects. It changes the whole interpreter, so code that
    calls ``run_perf_benchmark`` from its own process does not get it.
    """
    gc.collect()
    gc.freeze()
    return run_perf_benchmark(args)


if __name__ == '__main__':
    args = Arguments.from_args(parse_args())
    result = run_perf_benchmark_in_own_process(args)
    print(result)
