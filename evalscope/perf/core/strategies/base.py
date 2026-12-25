import asyncio
import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, AsyncIterator, List, Optional, Tuple

from evalscope.perf.arguments import Arguments
from evalscope.utils.logger import get_logger

if TYPE_CHECKING:
    from evalscope.perf.core.http_client import AioHttpClient
    from evalscope.perf.core.trace_router import TraceRouter
    from evalscope.perf.plugin.api.base import ApiPluginBase

logger = get_logger()


class BenchmarkStrategy(ABC):
    """Abstract base class for benchmark execution strategies.

    Subclasses implement the ``run`` coroutine which drives the actual
    request-dispatch loop.  All strategies share the same constructor
    signature so that callers can swap strategies transparently.

    Args:
        args: Benchmark configuration.
        api_plugin: API plugin instance.
        client: Shared HTTP client (already entered as async context manager).
        queue: Queue to which completed :class:`~evalscope.perf.utils.benchmark_util.BenchmarkData`
               objects are pushed for downstream metric collection.
    """

    def __init__(
        self,
        args: Arguments,
        api_plugin: 'ApiPluginBase | TraceRouter',
        client: 'AioHttpClient',
        queue: asyncio.Queue,
    ) -> None:
        self.args = args
        self.api_plugin = api_plugin
        self.client = client
        self.queue = queue
        # GPU-memory accounting is only meaningful when the model runs in this
        # process (``--api local`` in-process inference).  For remote APIs and
        # ``local_vllm`` (subprocess) the client process holds no CUDA memory,
        # so the measurement would be 0 and the per-request first-time
        # ``import torch`` would only block the event loop.  Skip it there.
        self.track_gpu_memory = args.api == 'local'

    @abstractmethod
    async def run(self) -> None:
        """Dispatch all requests and push results to ``self.queue``.

        The caller is responsible for:
        - awaiting ``queue.join()`` after this coroutine returns.
        - signalling its metrics consumer after the queue is drained.
        """

    @staticmethod
    def _compute_deadline(duration: Optional[float]) -> Optional[float]:
        """Translate a duration (seconds, may be ``None``) into a ``perf_counter`` deadline."""
        return None if duration is None else time.perf_counter() + duration

    @staticmethod
    async def _collect_requests(
        gen: AsyncIterator[Tuple[dict, bool]],
    ) -> List[Tuple[dict, bool]]:
        """Consume all ``(request, is_warmup)`` items from gen, preserving order.

        Unlike :meth:`_partition_requests` this keeps both kinds in one stream so
        a dispatcher can hand over without draining in-flight requests.
        """
        return [item async for item in gen]

    @staticmethod
    async def _partition_requests(
        gen: AsyncIterator[Tuple[dict, bool]],
    ) -> Tuple[List[dict], List[dict]]:
        """Consume all ``(request, is_warmup)`` items from gen.

        Returns:
            (warmup_requests, benchmark_requests) – two plain lists that can
            be iterated independently, enabling a clean two-phase dispatch
            without any buffer/closure complexity.
        """
        warmup: List[dict] = []
        benchmark: List[dict] = []
        async for request, is_warmup in gen:
            if is_warmup:
                warmup.append(request)
            else:
                benchmark.append(request)
        return warmup, benchmark
