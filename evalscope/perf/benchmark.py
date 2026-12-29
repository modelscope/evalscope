import asyncio
import threading
from contextlib import aclosing
from typing import TYPE_CHECKING, AsyncGenerator, List, Optional, Tuple

from evalscope.perf.arguments import Arguments
from evalscope.perf.core.http_client import AioHttpClient
from evalscope.perf.core.metrics_consumer import connect_test
from evalscope.perf.core.pipeline import run_benchmark_pipeline
from evalscope.perf.core.strategies import ClosedLoopStrategy, OpenLoopStrategy
from evalscope.perf.core.trace_router import TraceRouter
from evalscope.perf.multi_turn_args import _sample_int_or_range
from evalscope.perf.plugin import ApiRegistry, DatasetRegistry, WorkloadTraceDatasetPlugin
from evalscope.perf.plugin.api import (
    AnthropicMessagesPlugin,
    CustomPlugin,
    OpenaiEmbeddingPlugin,
    OpenaiPlugin,
    OpenaiRerankPlugin,
    OpenAIResponsesPlugin,
)
from evalscope.perf.utils.db_util import load_prompt, summary_result
from evalscope.perf.utils.handler import exception_handler
from evalscope.perf.utils.worker_util import resolve_dataset_generation_workers
from evalscope.utils.logger import get_logger
from evalscope.utils.tqdm_utils import ProgressTracker
from evalscope.utils.tqdm_utils import TqdmLogging as tqdm

if TYPE_CHECKING:
    from evalscope.perf.plugin import ApiPluginBase, DatasetPluginBase
    from evalscope.perf.utils.perf_models import BenchmarkSummary, PercentileResult
    from evalscope.perf.utils.trace_metrics import TraceLevelSummary
    from evalscope.perf.utils.workload_timeline import WorkloadThroughput

logger = get_logger()

# Only these concrete plugins vary a single top-level field for a repeated prompt.
# Subclasses may use a different or nested request format.
_PROMPT_TOKEN_FIELDS = {
    OpenaiPlugin: 'max_tokens',
    OpenAIResponsesPlugin: 'max_output_tokens',
    AnthropicMessagesPlugin: 'max_tokens',
    CustomPlugin: 'max_tokens',
}


def _load_dataset(args: Arguments) -> 'DatasetPluginBase':
    requested = args._current_number()
    dataset = DatasetRegistry.get_class(args.dataset)(args)
    delta = args._current_number() - requested
    tracker = ProgressTracker.get_current() if args.enable_progress_tracker else None
    if tracker and delta:
        tracker.adjust_total(delta)
    return dataset


@exception_handler
async def get_requests(
    args: Arguments, api_plugin: 'ApiPluginBase | TraceRouter', *, trace: Optional[WorkloadTraceDatasetPlugin] = None
) -> AsyncGenerator[Tuple[dict, bool], None]:
    """Generate requests with warmup marking.

    Yields ``(request_dict, is_warmup)`` tuples.  The first ``warmup_count``
    requests are marked ``is_warmup=True`` and excluded from final metrics.
    The normal stream has ``warmup_count + args.number`` requests. Overlap
    exclusion can consume more requests until the measured quota is reached.
    """
    warmup_count = args.warmup_count
    total_count = args.total_count

    if warmup_count > 0:
        logger.info(f'Warmup enabled: {warmup_count} warmup requests (total: {total_count}, benchmark: {args.number})')

    async def _generate_from_prompt():
        """Generate requests by repeating a single prompt."""
        prompt = load_prompt(args.prompt)
        messages = [{'role': 'user', 'content': prompt}] if args.apply_chat_template else prompt
        request = api_plugin.build_request(messages)
        plugin_type = type(api_plugin)
        resample = (
            isinstance(args.max_tokens, list)
            and request is not None
            and plugin_type not in (OpenaiEmbeddingPlugin, OpenaiRerankPlugin)
        )
        field = _PROMPT_TOKEN_FIELDS.get(plugin_type)
        # Keep an unsent copy: the HTTP client pops metadata from the body it sends.
        template = request.copy() if resample and field else None
        count = 0
        while count < total_count or (args.exclude_warmup_overlap and warmup_count > 0):
            if resample and count > 0:
                if template is None:
                    request = api_plugin.build_request(messages)
                else:
                    request = template.copy()
                    limit = _sample_int_or_range(args.max_tokens)
                    request[field] = (args.extra_args or {}).get(field, limit)
            yield request, count < warmup_count
            count += 1

    async def _generate_from_dataset():
        """Generate requests by cycling through a dataset."""
        message_generator = trace if trace is not None else _load_dataset(args)
        if (
            isinstance(message_generator, WorkloadTraceDatasetPlugin)
            and message_generator.apis
            and not isinstance(api_plugin, TraceRouter)
        ):
            raise ValueError('Per-record api requires a TraceRouter. Use run_benchmark to prepare trace routing.')
        # Re-read: dataset plugins may adjust args.number / args.warmup_num.
        total_count = args.total_count
        warmup_count = args.warmup_count
        supports_parallel_generation = message_generator.supports_parallel_message_generation(total_count)
        dataset_generation_workers = resolve_dataset_generation_workers(
            args=args,
            total_count=total_count,
            supports_parallel_generation=supports_parallel_generation,
        )
        dataset_messages: List = []

        if dataset_generation_workers > 1:
            logger.info(f'Using {dataset_generation_workers} workers for CPU-bound request generation.')
            dataset_messages = message_generator.build_messages_parallel(
                total_count=total_count,
                workers=dataset_generation_workers,
            )
        else:
            # Load dataset messages into memory (limited by total_count).
            with tqdm(
                message_generator.build_messages(),
                desc='Generating[requests]',
                total=total_count,
                initial=0,
                logger=logger,
            ) as pbar:
                for messages in pbar:
                    dataset_messages.append(messages)
                    if len(dataset_messages) >= total_count:
                        break

        if not dataset_messages:
            raise ValueError('Dataset is empty!')

        # Yield requests cyclically until total count is reached.
        count = 0
        dataset_index = 0
        num_messages = len(dataset_messages)
        replenish_random = args.exclude_warmup_overlap and warmup_count > 0 and args.dataset == 'random'
        tail = None
        stop = threading.Event()
        message_index = 0

        # Abort if the API plugin rejects every message in a batch.
        consecutive_skips = 0
        while count < total_count or (args.exclude_warmup_overlap and warmup_count > 0):
            if tail is None and replenish_random and count >= total_count and dataset_index == 0:
                tail = message_generator.replacement_messages(message_index, stop)
                dataset_messages = []  # The initial stream will never be replayed.
                num_messages = max(args.parallel, args.prefix_count)
            if tail is None:
                messages = dataset_messages[dataset_index]
            else:
                worker = asyncio.create_task(asyncio.to_thread(next, tail, None))
                try:
                    messages = await asyncio.shield(worker)
                except asyncio.CancelledError:
                    stop.set()
                    await asyncio.gather(worker, return_exceptions=True)
                    raise
                if messages is None:
                    raise RuntimeError('Random replacement stream ended unexpectedly.')
            request = api_plugin.build_request(messages)
            if request is not None:
                yield request, count < warmup_count
                count += 1
                consecutive_skips = 0
            else:
                consecutive_skips += 1
                if consecutive_skips >= num_messages:
                    raise ValueError(
                        f'{type(api_plugin).__name__}.build_request() returned None for every one of '
                        f'the {num_messages} dataset message(s); no request could be generated.'
                    )
            message_index += 1
            dataset_index = (dataset_index + 1) % num_messages

    # Dispatch based on arguments.
    if args.prompt:
        generator = _generate_from_prompt()
    elif args.dataset:
        generator = _generate_from_dataset()
    else:
        raise ValueError('Either prompt or dataset is required!')

    # Yield requests without rate limiting; open-loop strategies apply the
    # Poisson sleep in their dispatch loop so the interval falls between
    # consecutive dispatches rather than during pre-collection.
    async with aclosing(generator):
        async for request, is_warmup in generator:
            yield request, is_warmup


def _log_warmup_handoff(args: Arguments) -> None:
    """Warn when warmup cannot keep the start-up burst out of the measured window."""
    parallel = args.parallel
    warmup_count = args.warmup_count

    if args.exclude_warmup_overlap and warmup_count > 0:
        return  # The opening cohort is excluded until the last warmup finishes.
    if parallel <= 1 or warmup_count >= parallel:
        return

    if warmup_count == 0:
        reason = f'Warmup is disabled, so the first {parallel} requests are released at once'
    else:
        uncovered = parallel - warmup_count
        reason = (
            f'Warmup covers only {warmup_count} of the {parallel} concurrency slots, so '
            f'{uncovered} measured requests are released at once alongside it'
        )

    logger.warning(
        f'{reason} against an idle server. Their TTFT carries the start-up burst and can dominate '
        f'the reported percentiles. Pass --warmup-num {parallel} to keep that burst out of the '
        f'measured window, or {2 * parallel} if you also read the max column.'
    )


@exception_handler
async def run_benchmark(
    args: Arguments,
) -> Tuple['BenchmarkSummary', 'PercentileResult', Optional['TraceLevelSummary'], Optional['WorkloadThroughput']]:
    """Run a single-turn benchmark.

    Dispatches requests using either :class:`~evalscope.perf.core.strategies.OpenLoopStrategy`
    or :class:`~evalscope.perf.core.strategies.ClosedLoopStrategy` depending on
    ``args.open_loop``.

    Args:
        args: Benchmark configuration.

    Returns:
        4-tuple of ``(summary, percentiles, trace_summary, workload_throughput)``.
    """
    # Validate the complete trace before probing either endpoint. Loading it
    # twice would also reset its warmup count and apply the record cap twice.
    trace = _load_dataset(args) if args.dataset == 'workload_trace' and not args.prompt else None
    if trace is not None and trace.apis:
        api_plugin = TraceRouter(args, trace)
        for plugin in api_plugin.plugins.values():
            await connect_test(plugin.param, plugin)
    else:
        api_plugin = ApiRegistry.get_class(args.api)(args)
        await connect_test(args, api_plugin)

    if not args.open_loop:
        _log_warmup_handoff(args)

    if args.open_loop:
        queue: asyncio.Queue = asyncio.Queue()
    else:
        queue = asyncio.Queue(maxsize=max(1, args.parallel * args.queue_size_multiplier))

    client = AioHttpClient(args, api_plugin)
    async with client:
        request_gen = get_requests(args, api_plugin, trace=trace)
        # Let the exhausted generator release the source records before dispatch.
        del trace
        if args.open_loop:
            strategy = OpenLoopStrategy(args, api_plugin, client, queue, request_gen)
        else:
            strategy = ClosedLoopStrategy(args, api_plugin, client, queue, request_gen)

        metrics, trace_summary, workload_timeline, result_db_path = await run_benchmark_pipeline(
            strategy.run(), queue, args, api_plugin
        )

    return summary_result(
        args,
        metrics,
        result_db_path,
        trace_summary=trace_summary,
        workload_timeline=workload_timeline,
    )
