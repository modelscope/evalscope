"""Code execution sandbox mixin backed by :class:`SandboxService`.

This mixin is for benchmarks that execute generated code during scoring
(``match_score`` / verifier logic). It owns a benchmark-level sandbox pool and
does not model a full per-sample agent environment.

The mixin only:

* decides whether a benchmark wants code execution sandboxing (``use_sandbox``);
* resolves the engine + sandbox config from ``TaskConfig`` + ``BenchmarkMeta``;
* exposes a simple ``execute_code_in_sandbox`` facade for adapters.
"""

import secrets
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Union

from evalscope.api.metric import MetricUnavailableError
from evalscope.api.sandbox import (
    DockerImageSpec,
    PoolHandle,
    SandboxEngine,
    build_and_acquire_pool_sync,
    prepare_docker_image,
    resolve_engine,
    resolve_sandbox_config,
)
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner
from evalscope.utils.function_utils import thread_safe
from evalscope.utils.logger import get_logger

if TYPE_CHECKING:
    from ms_enclave.sandbox.manager import SandboxManager

    from evalscope.api.benchmark import BenchmarkMeta
    from evalscope.config import TaskConfig

logger = get_logger()


INFRASTRUCTURE_ERROR_KEY = 'infrastructure_error'
"""Result key set when the sandbox could not run the code (as opposed to the code failing)."""

_EXECUTOR_FAILURE_PREFIXES = ('Execution failed: ', 'Failed to upload Python script')
"""Error text ms-enclave's executors return, with no output, when their own call fails.

The executors catch exceptions from uploading the script or starting the command and return them as
``ERROR`` results with an empty output and one of these messages, instead of raising. A program that
runs and fails returns its own stderr instead.
"""

_POOL_WAIT_TIMEOUT_TEXT = 'waiting for available sandbox'
"""Text of the ``TimeoutError`` the local and HTTP pool managers raise when no sandbox frees up."""

_SANDBOX_GRACE_SECONDS = 15
"""Margin over the program deadline: ms-enclave kills the program at its deadline (``timeout -k 5s``)
and stops waiting for its output 10 s after it."""


class _SandboxUnavailable(Exception):
    """The pool or the transport raised: no sandbox gave a verdict on the program."""


def _mentions_timeout(text: str) -> bool:
    lowered = text.lower()
    return 'timeout' in lowered or 'timed out' in lowered


def _is_executor_failure(result: Dict[str, Any]) -> bool:
    """True when an executor reports that it could not run the program, as returned by ms-enclave.

    A timeout is left out: on a remote sandbox (VolcEngine) the request timeout is the program's own
    deadline, so ``Execution failed: <timeout>`` can mean the program ran too long. Such a result
    stays a failed attempt, as before.
    """
    from ms_enclave.sandbox.model import ExecutionStatus

    error = result.get('error') or ''
    if not (result.get('status') == ExecutionStatus.ERROR and not result.get('output') and isinstance(error, str)):
        return False
    if error.startswith('Failed to upload Python script'):
        return True
    reason = error[len('Execution failed: ') :] if error.startswith('Execution failed: ') else ''
    return bool(reason.strip()) and not _mentions_timeout(reason)


def _timeout_in_chain(exc: BaseException) -> bool:
    """True when ``exc`` or an exception it was raised from is a timeout."""
    import asyncio
    import concurrent.futures as cf

    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, (TimeoutError, asyncio.TimeoutError, cf.TimeoutError)):
            return True
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return False


def add_completion_marker(program: str) -> 'tuple[str, str]':
    """Append a line that prints a fresh random marker once everything before it has run.

    A zero exit code alone does not show that the tests ran: a solution that calls ``sys.exit(0)``
    or ``os._exit(0)`` before them also exits with 0. The marker is printed only when the program
    reaches its end, and the solution cannot know it in advance.
    """
    marker = f'__EVALSCOPE_TESTS_COMPLETED_{secrets.token_hex(16)}__'
    return f'{program}\nprint({marker!r}, flush=True)\n', marker


def reached_completion_marker(result: Dict[str, Any], marker: str) -> bool:
    """True when the program exited successfully and printed ``marker``.

    Raises:
        MetricUnavailableError: The sandbox itself failed, so the solution was never judged and
            the sample must be excluded rather than counted as a failed attempt.
    """
    if result.get(INFRASTRUCTURE_ERROR_KEY):
        raise MetricUnavailableError(f'Sandbox execution unavailable: {result.get("error")}')
    return result.get('status') == 'success' and marker in (result.get('output') or '')


class CodeExecutionBackend(ABC):
    """Abstract base class for code execution sandbox backends.

    Kept so alternative non-ms_enclave backends can be plugged in later.
    Today there is a single implementation (:class:`EnclaveCodeExecutionBackend`).
    """

    def __init__(self, benchmark_meta: 'BenchmarkMeta', task_config: 'TaskConfig'):
        self._benchmark_meta = benchmark_meta
        self._task_config = task_config

    @abstractmethod
    def start(self) -> None:
        """Initialise and warm the sandbox backend."""

    @abstractmethod
    def is_ready(self) -> bool:
        """Return True after :meth:`start` completed successfully."""

    @abstractmethod
    def execute(self, code: Union[str, List[str]], timeout: int, language: str) -> Dict[str, Any]:
        """Execute code and return a status dict."""

    @abstractmethod
    def stop(self) -> None:
        """Release any sandbox-local resources (not the service itself)."""


class EnclaveCodeExecutionBackend(CodeExecutionBackend):
    """ms_enclave-backed code execution pool delegating to :class:`SandboxService`."""

    def __init__(
        self,
        benchmark_meta: 'BenchmarkMeta',
        task_config: 'TaskConfig',
        image_spec_provider: Optional[Callable[[], Optional[DockerImageSpec]]] = None,
    ):
        super().__init__(benchmark_meta, task_config)
        self._pool_handle: Optional[PoolHandle] = None
        self._pool_size: int = self._resolve_pool_size()
        self._image_spec_provider = image_spec_provider

    def _resolve_pool_size(self) -> int:
        if not self._task_config:
            return 1
        sandbox = self._task_config.sandbox
        if sandbox is not None and sandbox.pool_size:
            return int(sandbox.pool_size)
        return int(getattr(self._task_config, 'eval_batch_size', 1) or 1)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        engine = self._resolve_engine()
        sandbox_cfg_dict = self._resolve_sandbox_config_dict()
        manager_config = self._resolve_manager_config()

        if engine is SandboxEngine.DOCKER:
            image_spec = self._image_spec_provider() if self._image_spec_provider is not None else None
            if image_spec is not None:
                result = prepare_docker_image(image_spec)
                sandbox_cfg_dict = dict(sandbox_cfg_dict)
                sandbox_cfg_dict['image'] = result.image_tag
                logger.info(f'Sandbox image prepared: {result.image_tag} (reused={result.reused})')

        self._pool_handle = build_and_acquire_pool_sync(
            engine=engine,
            pool_size=self._pool_size,
            sandbox_config_dict=sandbox_cfg_dict,
            manager_config=manager_config,
        )

    def is_ready(self) -> bool:
        return self._pool_handle is not None

    def execute(self, code: Union[str, List[str]], timeout: int, language: str) -> Dict[str, Any]:
        import asyncio
        import concurrent.futures as cf

        from ms_enclave.sandbox.model import ExecutionStatus

        async def _execute_async():
            if language.lower() == 'python':
                tool_name = 'python_executor'
                parameters = {'code': code, 'timeout': timeout}
            elif language.lower() == 'shell':
                tool_name = 'shell_executor'
                parameters = {'command': code, 'timeout': timeout}
            else:
                tool_name = 'multi_code_executor'
                parameters = {'code': code, 'language': language, 'run_timeout': timeout}

            if not self._pool_handle:
                raise _SandboxUnavailable('Sandbox backend is not initialized')

            try:
                return await self._pool_handle.execute_tool(tool_name, parameters)
            except Exception as exc:
                # A raised error comes from the pool or the transport, not from the program, unless
                # it is a timeout: a remote request can time out while the program is still running,
                # so only the pool's wait for a free sandbox is known to come before execution.
                if _timeout_in_chain(exc) and _POOL_WAIT_TIMEOUT_TEXT not in str(exc):
                    raise
                raise _SandboxUnavailable(f'{type(exc).__name__}: {exc}') from exc

        def _unavailable(error: str) -> Dict[str, Any]:
            return {
                'status': ExecutionStatus.ERROR,
                'error': error,
                INFRASTRUCTURE_ERROR_KEY: True,
                'metadata': {'code': code, 'language': language},
            }

        budget = self._wait_budget() + timeout + _SANDBOX_GRACE_SECONDS
        try:
            result = AsyncioLoopRunner.run(_execute_async(), timeout=budget)
        except _SandboxUnavailable as exc:
            logger.error(f'Sandbox could not run the code: {exc}')
            return _unavailable(str(exc))
        except Exception as exc:
            if not _timeout_in_chain(exc):
                logger.exception(f'Code execution in sandbox failed: {exc!r}')
                return _unavailable(str(exc))
            # A timeout of unknown origin may be the program running past its deadline, so it
            # counts as a failed attempt. The budget includes the pool's wait for a free sandbox,
            # so time spent queued is not charged to the program.
            logger.error(f'Code execution in sandbox timed out: {exc!r}')
            return {
                'status': ExecutionStatus.TIMEOUT,
                'error': 'Code execution timed out.',
                'metadata': {'code': code, 'language': language},
            }

        dumped = result.model_dump(exclude_none=True)
        if _is_executor_failure(dumped):
            logger.error(f'Sandbox could not run the code: {dumped.get("error")}')
            dumped[INFRASTRUCTURE_ERROR_KEY] = True
        return dumped

    def _wait_budget(self) -> float:
        """Seconds the pool may wait for a free sandbox before it raises ``TimeoutError``.

        Time spent queued must not count against the program's deadline: a sample that waits for a
        busy pool has not run yet.
        """
        from ms_enclave.sandbox.model.constants import DEFAULT_POOL_EXECUTION_TIMEOUT

        manager = getattr(self._pool_handle, 'manager', None)
        configured = getattr(getattr(manager, 'config', None), 'timeout', None)
        return float(configured or DEFAULT_POOL_EXECUTION_TIMEOUT)

    def stop(self) -> None:
        # Manager lifecycle is owned by SandboxService; we only drop our pool reference.
        self._pool_handle = None

    # ------------------------------------------------------------------
    # Config resolution helpers
    # ------------------------------------------------------------------

    def _resolve_engine(self) -> SandboxEngine:
        return resolve_engine(self._task_config.sandbox.engine)

    def _resolve_manager_config(self) -> Dict[str, Any]:
        return dict(self._task_config.sandbox.manager_config or {})

    def _resolve_sandbox_config_dict(self) -> Dict[str, Any]:
        meta_default = dict(getattr(self._benchmark_meta, 'sandbox_config', None) or {})
        return resolve_sandbox_config(meta_default, self._task_config.sandbox)

    # ------------------------------------------------------------------
    # Accessor used by ``CodeExecutionSandboxMixin.sandbox_manager``
    # ------------------------------------------------------------------

    @property
    def manager(self) -> Optional['SandboxManager']:
        return self._pool_handle.manager if self._pool_handle else None


class CodeExecutionSandboxMixin:
    """Mixin for benchmarks that execute generated code in a sandbox pool."""

    def __init__(self, benchmark_meta: 'BenchmarkMeta', task_config: Optional['TaskConfig'] = None):
        self._benchmark_meta = benchmark_meta
        self._task_config = task_config

        self._backend: Optional[CodeExecutionBackend] = None
        """Code execution sandbox backend instance."""

        super().__init__(benchmark_meta=benchmark_meta, task_config=task_config)

    @property
    def use_sandbox(self) -> bool:
        """Return whether to use sandboxed code execution for the benchmark."""
        if not self._task_config or self._task_config.sandbox is None:
            return False
        return bool(self._task_config.sandbox.enabled)

    @property
    def sandbox_manager(self) -> Optional['SandboxManager']:
        """Get the underlying SandboxManager instance (or ``None`` if not started)."""
        if isinstance(self._backend, EnclaveCodeExecutionBackend):
            return self._backend.manager
        return None

    def _get_backend(self) -> CodeExecutionBackend:
        if self._backend:
            return self._backend
        self._backend = EnclaveCodeExecutionBackend(
            self._benchmark_meta,
            self._task_config,
            image_spec_provider=self.get_sandbox_image_spec,
        )
        return self._backend

    def get_sandbox_image_spec(self) -> Optional[DockerImageSpec]:
        """Return a benchmark-level Docker image spec for the code execution pool, if needed."""
        return None

    @thread_safe
    def ensure_sandbox_ready(self) -> bool:
        """Ensure the sandbox backend is initialized.  Thread-safe and idempotent."""
        if not self.use_sandbox:
            return False

        backend = self._get_backend()
        if backend.is_ready():
            return True

        backend.start()
        return True

    def execute_code_in_sandbox(
        self,
        code: Union[str, List[str]],
        timeout: int = 60,
        language: str = 'python',
    ) -> Dict[str, Any]:
        """Execute code in the sandbox."""
        if not self.ensure_sandbox_ready():
            logger.warning('Sandbox is not initialized.')
            return {'error': 'Sandbox is not initialized.'}

        return self._get_backend().execute(code, timeout, language)

    def sandbox_finalize(self, *args, **kwargs):
        """Finalize the sandbox backend.

        Manager lifecycle is owned by :class:`SandboxService` and cleaned up
        in an ``atexit`` hook; this only drops backend-local references.
        """
        if self._backend:
            self._backend.stop()
