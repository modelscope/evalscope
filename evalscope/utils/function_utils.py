import asyncio
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from functools import wraps
from typing import Awaitable, Callable, List, Literal, Optional, Sequence, Tuple, Type, TypeVar

from evalscope.utils import asyncio_runtime
from evalscope.utils.logger import get_logger
from evalscope.utils.tqdm_utils import TqdmLogging as tqdm

logger = get_logger()

T = TypeVar('T')
R = TypeVar('R')

# Global lock to safely create per-instance locks in decorators
_THREAD_SAFE_GLOBAL_LOCK = threading.RLock()


def thread_safe(func: Callable[..., T]) -> Callable[..., T]:
    """Thread-safe decorator.
    - If decorating a bound method, uses a per-instance, per-method lock.
    - If decorating a function, uses a function-scoped lock.
    """
    func_lock = threading.RLock()
    lock_attr_name = f'__lock_{func.__name__}'

    @wraps(func)
    def wrapper(*args, **kwargs):
        # Prefer per-instance lock if the first arg looks like 'self'
        if args and hasattr(args[0], '__dict__'):
            self_obj = args[0]
            lock = getattr(self_obj, lock_attr_name, None)
            if lock is None:
                with _THREAD_SAFE_GLOBAL_LOCK:
                    lock = getattr(self_obj, lock_attr_name, None)
                    if lock is None:
                        lock = threading.RLock()
                        setattr(self_obj, lock_attr_name, lock)
        else:
            lock = func_lock

        with lock:
            return func(*args, **kwargs)

    return wrapper


def run_once(func: Callable[..., T]) -> Callable[..., T]:
    """Decorator to ensure a function is executed at most once across threads."""
    lock = threading.RLock()
    has_run: bool = False
    result: Optional[T] = None

    @wraps(func)
    def wrapper(*args, **kwargs):
        nonlocal has_run, result
        if has_run:
            return result
        # Double-checked locking to avoid redundant locking on hot path
        with lock:
            if not has_run:
                result = func(*args, **kwargs)
                has_run = True
        return result

    return wrapper


_DEFAULT_MAX_SLEEP = 60.0
"""Upper bound for a single exponential-backoff sleep."""


def _retry_after_seconds(e: Exception) -> Optional[float]:
    """Read a numeric ``Retry-After`` header from an API exception, or ``None``.

    Read defensively through ``getattr``: not every OpenAI-compatible backend wraps errors
    in an ``APIStatusError`` carrying a response, and non-numeric (HTTP-date) values are
    left to the backoff ladder instead of being parsed here.
    """
    response = getattr(e, 'response', None)
    headers = getattr(response, 'headers', None)
    if headers is None:
        return None
    raw = headers.get('retry-after') if hasattr(headers, 'get') else None
    if raw is None and hasattr(headers, 'items'):
        for key, value in headers.items():
            if isinstance(key, str) and key.lower() == 'retry-after':
                raw = value
                break
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds):
        return None
    return max(0.0, seconds)
    

def _retry_delay(
    attempt: int,
    e: Exception,
    sleep_interval: float,
    backoff: Literal['fixed', 'exponential'],
    max_sleep: float,
) -> float:
    """Sleep seconds before the next retry attempt.

    ``fixed`` keeps today's behaviour (a flat ``sleep_interval``). ``exponential`` grows
    with a cap and takes the gateway's ``Retry-After`` as a floor when present.
    """
    if backoff == 'fixed':
        return sleep_interval
    exponential = min(sleep_interval * (2**attempt), max_sleep)
    hint = _retry_after_seconds(e)
    # The server's minimum wait may exceed the exponential-backoff cap.
    return max(exponential, hint) if hint is not None else exponential


def retry_call(
    func: Callable[..., T],
    *args,
    retries: Optional[int] = 3,
    sleep_interval: float = 0,
    no_retry_exceptions: Tuple[Type[Exception], ...] = (),
    backoff: Literal['fixed', 'exponential'] = 'fixed',
    max_sleep: float = _DEFAULT_MAX_SLEEP,
    max_total_wait: Optional[float] = None,
    sleep: Callable[[float], None] = time.sleep,
    **kwargs,
) -> T:
    """Function that retries a function call up to `retries` times if an exception occurs.

    `retries` is the total number of attempts: `None` falls back to the default and values
    below 1 are clamped to 1, so the wrapped call is always made at least once.

    Exceptions matching `no_retry_exceptions` are re-raised immediately instead of being
    retried (e.g. non-retryable 4xx client errors handled by the caller itself).

    `backoff='fixed'` (the default) sleeps the flat `sleep_interval`, exactly as before.
    `backoff='exponential'` grows the wait with a `max_sleep` cap, honors the gateway's
    `Retry-After` header as a floor even when `sleep_interval` is zero. When supplied,
    `max_total_wait` bounds total outer-retry sleeping time, excluding request execution
    and SDK retries. If the next wait would exceed it, the last exception is re-raised.
    `sleep` is injectable for deterministic tests.
    """
    total_attempts = 3 if retries is None else max(1, retries)
    total_wait = 0.0
    for attempt in range(total_attempts):
        try:
            return func(*args, **kwargs)
        except no_retry_exceptions:
            # Non-retryable errors must reach the caller's own handler without delay.
            raise
        except Exception as e:
            if attempt < total_attempts - 1:
                if sleep_interval > 0 or backoff == 'exponential':
                    delay = _retry_delay(attempt, e, sleep_interval, backoff, max_sleep)
                    if delay <= 0:
                        continue
                    if max_total_wait is not None and total_wait + delay > max_total_wait:
                        logger.error(
                            f'Attempt {attempt + 1} / {total_attempts} failed: {e}. '
                            f'Total wait {total_wait:.0f}s would exceed max_total_wait '
                            f'{max_total_wait:.0f}s; giving up.'
                        )
                        raise
                    logger.warning(f'Attempt {attempt + 1} / {total_attempts} failed: {e}. Retrying...')
                    sleep(delay)
                    total_wait += delay
            else:
                raise


async def async_retry_call(
    func: Callable[..., Awaitable[T]],
    *args,
    retries: Optional[int] = 3,
    sleep_interval: float = 0,
    no_retry_exceptions: Tuple[Type[Exception], ...] = (),
    backoff: Literal['fixed', 'exponential'] = 'fixed',
    max_sleep: float = _DEFAULT_MAX_SLEEP,
    max_total_wait: Optional[float] = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    **kwargs,
) -> T:
    """Async version of retry_call. Retries an async function call up to `retries` times if an exception occurs.

    `retries` is the total number of attempts: `None` falls back to the default and values
    below 1 are clamped to 1, so the wrapped call is always made at least once.

    Exceptions matching `no_retry_exceptions` are re-raised immediately instead of being
    retried (e.g. non-retryable 4xx client errors handled by the caller itself).

    The `backoff` / `max_sleep` / `max_total_wait` / `sleep` parameters mirror the sync
    `retry_call`; see there for the full contract.
    """
    total_attempts = 3 if retries is None else max(1, retries)
    total_wait = 0.0
    for attempt in range(total_attempts):
        try:
            return await func(*args, **kwargs)
        except no_retry_exceptions:
            # Non-retryable errors must reach the caller's own handler without delay.
            raise
        except Exception as e:
            if attempt < total_attempts - 1:
                if sleep_interval > 0 or backoff == 'exponential':
                    delay = _retry_delay(attempt, e, sleep_interval, backoff, max_sleep)
                    if delay <= 0:
                        continue
                    if max_total_wait is not None and total_wait + delay > max_total_wait:
                        logger.error(
                            f'Attempt {attempt + 1} / {total_attempts} failed: {e}. '
                            f'Total wait {total_wait:.0f}s would exceed max_total_wait '
                            f'{max_total_wait:.0f}s; giving up.'
                        )
                        raise
                    logger.warning(f'Attempt {attempt + 1} / {total_attempts} failed: {e}. Retrying...')
                    await sleep(delay)
                    total_wait += delay
            else:
                raise


def run_in_threads_with_progress(
    items: Sequence[T],
    worker: Callable[[T], R],
    *,
    desc: str,
    max_workers: int,
    log_interval: Optional[int] = None,
    on_result: Optional[Callable[[T, R], None]] = None,
    on_error: Optional[Callable[[T, Exception], None]] = None,
    skip_failed: bool = False,
    initial: int = 0,
    total: Optional[int] = None,
) -> List[R]:
    """
    Execute a collection of tasks concurrently with a ThreadPoolExecutor while
    displaying a tqdm progress bar and emitting periodic heartbeat logs.

    Key behaviors:
    - Concurrency: Uses up to `min(len(items), max_workers)` threads.
    - Progress: A tqdm bar advances when each task finishes (success or failure).
    - Heartbeat: If no tasks finish within `log_interval` seconds, a status line is logged.
    - Ordering: Results preserve the original input order.
    - Error handling:
        * If `on_error` is provided, it is called for each failed item; execution continues
          unless `on_error` itself raises.
        * If `on_error` is None, the first exception is raised immediately and stops processing.
    - Callbacks:
        * `on_result(item, result)` is called after a successful result is obtained.
        * Both callbacks run in the main thread (not worker threads).

    Args:
        items: A sequence of items (inputs) to process. Converted to a list internally.
        worker: A callable executed in threads to process a single item and return a result.
        desc: A short text shown as the tqdm progress bar description.
        max_workers: Upper bound on the number of concurrent threads.
        log_interval: Interval (in seconds) to wait before emitting a heartbeat log if
            no tasks complete in that window.
        on_result: Optional callback invoked as on_result(item, result) after success.
        on_error: Optional callback invoked as on_error(item, exception) on failure. If omitted,
            the exception is propagated and the function terminates early.
        skip_failed: If True, items whose tasks raised an exception (and were handled by
            `on_error`) are omitted from the returned list. Only meaningful when `on_error`
            is provided; otherwise exceptions are always propagated.
        initial: Number of already-completed items (e.g. loaded from cache). The progress
            bar will start at this offset so the full work is visible.
        total: Override the displayed total. Defaults to ``initial + len(items)``.

    Returns:
        A list of results in the original input order.
        If some tasks fail and `on_error` is provided (and does not re-raise), those slots
        are omitted when `skip_failed=True`, otherwise they appear as ``None``.

    Raises:
        Exception: Propagates the first task exception if `on_error` is not provided, or if
        `on_error` re-raises.

    Notes:
        - The function is blocking until all tasks complete or an exception is propagated.
        - Use `on_error` to implement "best-effort" processing where failures are logged
          and the rest continue.
    """
    indexed_work_items = list(enumerate(items))
    ordered_results: List[Optional[R]] = [None] * len(items)  # pre-allocated; preserves input order

    # Resolve progress-bar total: default to initial + actual workload size
    progress_bar_total = total if total is not None else initial + len(indexed_work_items)

    # Bound max_workers to actual workload size to avoid unnecessarily large thread pools
    effective_max_workers = max(1, min(max_workers, len(indexed_work_items)))

    # Wrap the worker so the per-thread asyncio loop (if any was lazily created
    # by AsyncioLoopRunner during the worker call) is shut down when the
    # worker returns. This avoids leaking one daemon thread + one event loop
    # per ThreadPoolExecutor worker across the eval lifetime.
    def _worker_with_loop_cleanup(item: T) -> R:
        try:
            return worker(item)
        finally:
            asyncio_runtime.AsyncioLoopRunner.shutdown_for_thread()

    with ThreadPoolExecutor(max_workers=effective_max_workers) as executor:
        with tqdm(
            total=progress_bar_total,
            initial=initial,
            desc=desc,
            mininterval=1,
            dynamic_ncols=True,
            logger=logger,
            log_interval=log_interval,
            track_progress=True,
        ) as pbar:
            # Submit tasks in a sliding window of size max_workers so that an early
            # failure does not leave many already-submitted futures still running.
            item_iter = iter(indexed_work_items)
            pending_futures: set = set()
            future_index_map: dict = {}

            def _try_submit_next():
                """Submit the next item from the iterator into the thread pool, if any remain."""
                try:
                    item_index, item = next(item_iter)
                    fut = executor.submit(_worker_with_loop_cleanup, item)
                    future_index_map[fut] = item_index
                    pending_futures.add(fut)
                except StopIteration:
                    pass

            # Fill the initial sliding window.
            for _ in range(max_workers):
                _try_submit_next()

            while pending_futures:
                completed_futures, _ = wait(pending_futures, timeout=1)
                if not completed_futures:
                    pbar.check_log()
                    continue

                for fut in completed_futures:
                    item_index = future_index_map.pop(fut)
                    pending_futures.discard(fut)
                    try:
                        result = fut.result()
                        ordered_results[item_index] = result
                        if on_result is not None:
                            on_result(items[item_index], result)
                        _try_submit_next()  # keep the window full on success
                    except Exception as error:
                        if on_error is not None:
                            on_error(items[item_index], error)  # may re-raise
                            _try_submit_next()  # error was tolerated, keep going
                        else:
                            raise
                    finally:
                        pbar.update(1)

    # Return results in input order; optionally compact out failed (None) slots
    if skip_failed:
        return [res for res in ordered_results if res is not None]
    return ordered_results
