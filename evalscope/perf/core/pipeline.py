import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any, Coroutine, Optional, Tuple

from evalscope.perf.arguments import Arguments
from evalscope.perf.core.metrics_consumer import statistic_benchmark_metric
from evalscope.perf.monitoring.config import MonitorFailure
from evalscope.utils.asyncio_runtime import cancel_and_wait
from evalscope.utils.logger import get_logger

logger = get_logger()

if TYPE_CHECKING:
    from evalscope.perf.core.trace_router import TraceRouter
    from evalscope.perf.monitoring.config import MonitorConfig
    from evalscope.perf.monitoring.manager import MonitorManager
    from evalscope.perf.plugin.api.base import ApiPluginBase
    from evalscope.perf.utils.benchmark_util import MetricsAccumulator
    from evalscope.perf.utils.trace_metrics import TraceLevelSummary
    from evalscope.perf.utils.workload_timeline import WorkloadTimeline


async def _watch_monitor(monitor: 'MonitorManager', config: 'MonitorConfig') -> None:
    try:
        await monitor.watch()
        raise RuntimeError('Monitor watcher exited unexpectedly')
    except MonitorFailure:
        raise
    except Exception as exc:
        if config.on_error == 'fail':
            raise
        logger.warning(f'Monitor watcher disabled; benchmark continues: {exc}')
    # Remain cancellable without waking FIRST_COMPLETED while requests are running.
    await asyncio.Event().wait()


async def run_benchmark_pipeline(
    producer: Coroutine[Any, Any, None],
    benchmark_data_queue: asyncio.Queue,
    args: Arguments,
    api_plugin: 'ApiPluginBase | TraceRouter',
) -> Tuple['MetricsAccumulator', 'TraceLevelSummary', 'WorkloadTimeline', str]:
    """Run one producer and its metrics consumer with coordinated cleanup."""
    completed_event = asyncio.Event()
    producer_task = None
    consumer_task = None
    monitor_task = None
    monitor = None
    completed = False
    drain_task: Optional[asyncio.Task[None]] = None

    try:
        if args.monitor is not None:
            try:
                from evalscope.perf.monitoring.manager import MonitorManager

                authorization = next(
                    (value for key, value in args.headers.items() if key.lower() == 'authorization'), None
                )
                monitor = MonitorManager(args.monitor.resolve(args.url, authorization), args.outputs_dir)
                await monitor.start()
                monitor_task = asyncio.create_task(_watch_monitor(monitor, args.monitor))
            except MonitorFailure:
                raise
            except Exception as exc:
                if args.monitor.on_error == 'fail':
                    raise
                logger.warning(f'Monitor startup failed; benchmark continues: {exc}')
        producer_task = asyncio.create_task(producer)
        consumer_task = asyncio.create_task(
            statistic_benchmark_metric(benchmark_data_queue, args, api_plugin, completed_event)
        )
        watched = [monitor_task] if monitor_task is not None else []
        done, _ = await asyncio.wait([producer_task, consumer_task, *watched], return_when=asyncio.FIRST_COMPLETED)
        if monitor_task in done:
            await monitor_task
        if consumer_task in done:
            await consumer_task
            raise RuntimeError('Metrics consumer exited before request production completed.')

        await producer_task
        drain_task = asyncio.create_task(benchmark_data_queue.join())
        done, _ = await asyncio.wait([drain_task, consumer_task, *watched], return_when=asyncio.FIRST_COMPLETED)
        if monitor_task in done:
            await monitor_task
        if consumer_task in done:
            await consumer_task
            raise RuntimeError('Metrics consumer exited before the result queue was drained.')

        await drain_task
        completed_event.set()
        result = await consumer_task
        if monitor is not None:
            try:
                monitor.check_messages()
            except MonitorFailure:
                raise
            except Exception as exc:
                if args.monitor.on_error == 'fail':
                    raise
                logger.warning(f'Monitor status check failed; benchmark continues: {exc}')
        completed = True
        return result
    finally:
        completed_event.set()
        tasks = [task for task in (producer_task, consumer_task, monitor_task) if task is not None]
        if producer_task is None:
            producer.close()
        if drain_task is not None:
            tasks.append(drain_task)
        await asyncio.gather(*(cancel_and_wait(task) for task in tasks), return_exceptions=True)
        if monitor is not None:
            try:
                await asyncio.to_thread(monitor.finish, Path(args.outputs_dir) / 'benchmark_data.db', completed)
            except Exception as exc:
                # Never replace a request failure or cancellation with a cleanup failure.
                if completed and (isinstance(exc, MonitorFailure) or args.monitor.on_error == 'fail'):
                    raise
                logger.warning(f'Monitor cleanup failed; raw results retained: {exc}')
