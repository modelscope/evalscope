"""Per-sample agent environment backed by Floo sandboxes.

``FlooAgentEnvironment`` runs each sample in an isolated Floo sandbox
through the ``floo-sandbox`` Python SDK, beside the local environment and
the ms_enclave-backed ``enclave`` / ``docker`` / ``volcengine`` / ``e2b``
environments. Floo is not an ms_enclave backend, so this environment talks
to the Floo API directly instead of going through ``SandboxService``.

Per-sample lifecycle, mirroring :class:`EnclaveAgentEnvironment`:

1. First :meth:`exec` call (or :meth:`prepare`) creates the sandbox
   (``App.lookup`` + ``Sandbox.create`` on the SDK's async ``.aio`` API).
2. The sandbox persists for the duration of the sample.
3. :meth:`close` terminates the sandbox.

Authentication: the Floo API key is read from the ``api_key`` argument or
the ``FLOO_KEY`` environment variable. The ``floo-sandbox`` SDK itself
reads ``FLOO_API_KEY``, so the resolved key is handed to it under that
name before the sandbox is created.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from evalscope.api.agent import AgentEnvironment
from evalscope.api.agent.types import ExecResult
from evalscope.api.registry import register_environment
from evalscope.utils.import_utils import check_import
from evalscope.utils.logger import get_logger

logger = get_logger()

_DEFAULT_APP_NAME = 'evalscope'
_DEFAULT_WORKDIR = '/workspace'
_DEFAULT_INTERPRETER: List[str] = ['bash', '-c']


def _render_command(
    cmd: List[str],
    *,
    interpreter: Sequence[str],
    cwd: Optional[str],
    env: Optional[Dict[str, str]],
    stdin: Optional[str] = None,
) -> str:
    """Render ``cmd`` as one shell string, following ``enclave.py``."""
    if len(cmd) == 3 and cmd[0] in {'bash', '/bin/bash'} and cmd[1] == '-c':
        command = cmd[2]
    else:
        command = ' '.join(shlex.quote(c) for c in cmd)
    if cwd:
        command = f'cd {shlex.quote(cwd)} && {command}'
    if env:
        exports = ' '.join(f'export {key}={shlex.quote(str(value))};' for key, value in env.items())
        command = f'{exports} {command}' if exports else command
    if stdin is not None:
        # The SDK's exec takes a command and no stdin, so the payload is
        # piped in by the shell, as in EnclaveAgentEnvironment.
        command = f'printf %s {shlex.quote(stdin)} | ( {command} )'
    return command


@register_environment('floo')
class FlooAgentEnvironment(AgentEnvironment):
    """Per-sample sandbox on Floo.

    Parameters
    ----------
    api_key:
        Floo API key. Defaults to the ``FLOO_KEY`` environment variable
        (falling back to the SDK's own ``FLOO_API_KEY``).
    app_name:
        Name of the Floo app the sandbox is created under; created when
        missing. Defaults to ``'evalscope'``.
    image:
        Sandbox image: a registry reference such as ``'python:3.11-slim'``
        or a ``floo_sandbox.Image`` instance. ``None`` uses the SDK's
        Debian slim image with Python.
    timeout:
        Default command timeout (seconds) used when :meth:`exec` is called
        without an explicit timeout.
    sandbox_timeout:
        Lifetime cap (seconds) passed to ``Sandbox.create``.
    env_vars:
        Environment variables set on the sandbox at creation time.
    interpreter:
        Command interpreter argv prefix the rendered command string is
        appended to. Defaults to ``['bash', '-c']``, as in
        :class:`EnclaveAgentEnvironment`.
    """

    name: str = 'floo'

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        app_name: str = _DEFAULT_APP_NAME,
        image: Optional[Any] = None,
        timeout: Optional[float] = None,
        sandbox_timeout: Optional[float] = 600.0,
        env_vars: Optional[Dict[str, str]] = None,
        interpreter: Optional[Sequence[str]] = None,
        **_: Any,
    ) -> None:
        # floo-sandbox is mandatory for this environment. Fail fast at
        # construction time, as EnclaveAgentEnvironment does for ms_enclave.
        check_import(
            'floo_sandbox', package='floo-sandbox', raise_error=True, feature_name='FlooAgentEnvironment'
        )

        self._api_key = api_key or os.environ.get('FLOO_KEY') or os.environ.get('FLOO_API_KEY')
        if not self._api_key:
            raise ValueError(
                'FlooAgentEnvironment requires a Floo API key: pass api_key=... or set the FLOO_KEY '
                'environment variable.'
            )
        self._app_name = app_name
        self._image = image
        self._timeout = 60.0 if timeout is None else float(timeout)
        self._sandbox_timeout = sandbox_timeout
        self._env_vars: Dict[str, str] = dict(env_vars or {})
        self._interpreter: List[str] = list(_DEFAULT_INTERPRETER if interpreter is None else interpreter)
        if not self._interpreter or any(not isinstance(part, str) or not part for part in self._interpreter):
            raise ValueError('FlooAgentEnvironment.interpreter must be a non-empty sequence of non-empty strings.')
        self._sandbox: Optional[Any] = None

    # ------------------------------------------------------------------
    # Sandbox lifecycle
    # ------------------------------------------------------------------

    async def prepare(self) -> None:
        """Create the sandbox now; subsequent commands and uploads reuse it."""
        await self._ensure_sandbox()

    async def _ensure_sandbox(self) -> Any:
        if self._sandbox is None:
            import floo_sandbox

            # The SDK signs in with FLOO_API_KEY; hand it the resolved key.
            os.environ['FLOO_API_KEY'] = self._api_key
            if isinstance(self._image, str):
                image = floo_sandbox.Image.from_registry(self._image)
            elif self._image is not None:
                image = self._image
            else:
                image = floo_sandbox.Image.debian_slim()
            app = await floo_sandbox.App.lookup.aio(self._app_name, create_if_missing=True)
            self._sandbox = await floo_sandbox.Sandbox.create.aio(
                app=app,
                image=image,
                timeout=None if self._sandbox_timeout is None else int(self._sandbox_timeout),
                env=self._env_vars or None,
                workdir=_DEFAULT_WORKDIR,
            )
            logger.debug(f'FlooAgentEnvironment: sandbox {self._sandbox.object_id} ready (app={self._app_name}).')
        return self._sandbox

    # ------------------------------------------------------------------
    # AgentEnvironment interface
    # ------------------------------------------------------------------

    async def exec(
        self,
        cmd: List[str],
        *,
        cwd: Optional[str] = None,
        input: Optional[str] = None,  # noqa: A002 - mirrors ABC signature
        timeout: Optional[float] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> ExecResult:
        sandbox = await self._ensure_sandbox()
        command = _render_command(cmd, interpreter=self._interpreter, cwd=cwd, env=env, stdin=input)
        timeout_s = float(timeout or self._timeout)

        from floo_sandbox.exception import SandboxTimeoutError

        started = time.monotonic()
        try:
            process = await sandbox.exec.aio(
                *self._interpreter,
                command,
                timeout=int(timeout_s),
                env=env,
            )
            await process.wait.aio()
        except SandboxTimeoutError:
            return ExecResult(returncode=-1, timed_out=True, duration=time.monotonic() - started)
        elapsed = time.monotonic() - started

        return ExecResult(
            returncode=process.returncode or 0,
            stdout=str(process.stdout.read() or ''),
            stderr=str(process.stderr.read() or ''),
            duration=elapsed,
        )

    async def put_dir(self, source_dir: Union[str, Path], target_dir: str) -> None:
        """Copy a host directory into the sandbox, file by file."""
        sandbox = await self._ensure_sandbox()
        source = Path(source_dir).expanduser()
        if not source.is_dir():
            raise FileNotFoundError(f'put_dir source is not a directory: {source}')
        for local_file in sorted(p for p in source.rglob('*') if p.is_file()):
            remote_path = f'{target_dir.rstrip("/")}/{local_file.relative_to(source).as_posix()}'
            await asyncio.to_thread(sandbox.filesystem.copy_from_local, str(local_file), remote_path)

    async def read_file(self, path: str, *, max_bytes: int) -> bytes:
        """Download a bounded binary file from the sandbox."""
        sandbox = await self._ensure_sandbox()
        data = await asyncio.to_thread(sandbox.filesystem.read_bytes, path)
        if len(data) > max_bytes:
            raise ValueError(f'FlooAgentEnvironment.read_file: {path} is {len(data)} bytes, over the {max_bytes} cap')
        return data

    async def close(self) -> None:
        """Terminate the per-sample sandbox (idempotent)."""
        if self._sandbox is not None:
            try:
                await self._sandbox.terminate.aio()
            finally:
                self._sandbox = None


__all__ = ['FlooAgentEnvironment']
