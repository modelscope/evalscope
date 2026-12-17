"""E2B orchestration shared by OSWorld-Verified and OSWorld 2.1."""

from __future__ import annotations

import json
import re
import threading
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Iterator

from evalscope.utils.logger import get_logger

from .runtime import DEFAULT_TEMPLATE, proxy_config

_ROOT = '/tmp/osworld'
_SOURCE = Path(__file__).parent
# Match the upstream provider's protected egress ranges.
_NETWORK = {
    'allow_public_traffic': False,
    'deny_out': (
        '10.0.0.0/8 100.64.0.0/10 169.254.0.0/16 172.16.0.0/12 192.0.0.0/24 192.168.0.0/16 '
        '198.18.0.0/15 224.0.0.0/4 240.0.0.0/4 ::1/128 fc00::/7 fe80::/10 ff00::/8'
    ).split(),
}


def _create(template: str, key: str, timeout: int) -> Any:
    try:
        from e2b import Sandbox
    except ImportError as exc:
        raise RuntimeError('Install e2b>=2.63.0 to run OSWorld.') from exc

    sandbox = Sandbox.create(template=template, api_key=key, secure=True, network=_NETWORK, timeout=timeout)
    if not sandbox.traffic_access_token:
        sandbox.kill()
        raise RuntimeError('E2B did not return a private traffic token.')
    return sandbox


class Evaluator:
    """Install one pinned runtime lazily per benchmark run, including concurrent runs of the agent loop."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sandbox = None

    def acquire(self, key: str, timeout: int, repo: str, commit: str, task_id: str) -> Any:
        """Provide a ready evaluator. A failed installation never becomes reusable."""
        with self._lock:
            if self._sandbox is None:
                get_logger().info(f'Preparing {repo} in a private E2B sandbox. This can take a few minutes.')
                sandbox = _create(DEFAULT_TEMPLATE, key, timeout)
                try:
                    sources = [_SOURCE / 'prepare.sh', _SOURCE / 'worker.py']
                    if repo == 'xlang-ai/OSWorld-V2':
                        sources.append(_SOURCE.parent / 'osworld_v2_1/runner.py')
                    sandbox.files.write_files([{'path': f'{_ROOT}/{p.name}', 'data': p.read_bytes()} for p in sources])
                    sandbox.commands.run(f'bash prepare.sh {repo} {commit}', cwd=_ROOT, timeout=600)
                except BaseException:
                    sandbox.kill()
                    raise
                self._sandbox = sandbox
            self._sandbox.set_timeout(timeout)
            if task_id == '051':
                self._sandbox.commands.run(
                    'command -v identify && command -v convert || (apt-get update -qq && apt-get install -qy imagemagick)',
                    user='root',
                    timeout=300,
                )
            return self._sandbox

    def close(self) -> None:
        """Release the evaluator after the benchmark, including interrupted runs."""
        if self._sandbox is not None:
            sandbox, self._sandbox = self._sandbox, None
            sandbox.kill()


class Desktop:
    """Exchange JSON lines with one remote worker. Only fetch screenshots and official results."""

    def __init__(self, judge: Any, process: Any, folder: str, directory: Path) -> None:
        self.judge = judge
        self.process = process
        self.events = iter(process)
        self.folder = folder
        self.directory = directory

    def request(self, payload: dict[str, Any] | None) -> dict[str, Any]:
        """Treat a transport error as a failed session, never as an agent action or a zero."""
        try:
            return self._exchange(payload)
        except (ValueError, RuntimeError, OSError):
            raise
        except Exception as exc:
            raise RuntimeError(f'OSWorld E2B request failed: {type(exc).__name__}') from exc

    def _exchange(self, payload: dict[str, Any] | None) -> dict[str, Any]:
        """Wait for a complete response, allowing the SDK to split lines across stream events."""
        self.process.send_stdin(json.dumps(payload) + '\n')
        line = ''
        for stdout, _, _ in self.events:
            line += stdout or ''
            if not line.endswith('\n'):
                continue
            response = json.loads(line)
            if 'error' in response:
                raise RuntimeError(response['error'])
            if 'screenshot' in response:
                name = response['screenshot']
                if not re.fullmatch(r'[0-9]+\.png', name):
                    raise ValueError('Unexpected OSWorld screenshot name')
                data = self.judge.files.read(f'{self.folder}/{name}', format='bytes')
                if not data.startswith(b'\x89PNG'):
                    raise RuntimeError('Invalid OSWorld screenshot')
                (self.directory / name).write_bytes(data)
            if 'reward' in response:
                data = self.judge.files.read(f'{self.folder}/result.json', format='bytes')
                raw = json.loads(data)
                if float(raw['score'] if isinstance(raw, dict) else raw) != response['reward']:
                    raise ValueError('Inconsistent OSWorld reward')
                (self.directory / 'result.json').write_bytes(data)
            return response
        raise RuntimeError('OSWorld worker exited before replying.')


@contextmanager
def desktop_session(
    evaluator: Evaluator,
    directory: Path,
    template: str,
    api_key: str,
    proxy: bool,
    timeout: int,
    *,
    repo: str,
    commit: str,
    task_id: str,
    files: dict[str, Path],
    extra_env: dict[str, str] | None = None,
) -> Iterator[Desktop]:
    """Keep management credentials on the host and grant each worker access to just its desktop."""
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]*:[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', template):
        raise ValueError('OSWorld requires an immutable E2B template ID or name followed by :build_id.')
    if not api_key:
        raise ValueError('OSWorld requires E2B_API_KEY.')
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    folder = f'{_ROOT}/{uuid.uuid4().hex}'
    env = dict(
        extra_env or {},
        E2B_ATTEMPT_DIR=folder,
        TMPDIR=folder,
        DISPLAY=':0',
        GUEST_TEMPLATE=template,
        OSWORLD_CAMPAIGN_ID='evalscope',
        OSWORLD_STRICT_SETUP_TRANSPORT='1',
        OSWORLD_FILE_BASE_URL=f'{folder}/assets',
        PYTHONPATH=f'{_ROOT}/osworld:{_ROOT}/relay:{_ROOT}/relay/provider',
        PATH=f'{_ROOT}/osworld/.venv/bin:/usr/local/bin:/usr/bin:/bin',
    )
    if proxy:
        files['proxy.json'] = Path(proxy_config())
        env['PROXY_CONFIG_FILE'] = f'{folder}/proxy.json'
    judge = evaluator.acquire(api_key, timeout, repo, commit, task_id)
    with ExitStack() as stack:
        judge.files.make_dir(folder)
        stack.callback(judge.files.remove, folder)
        if files:
            with ExitStack() as inputs:
                judge.files.write_files(
                    [
                        {'path': f'{folder}/{name}', 'data': inputs.enter_context(path.open('rb'))}
                        for name, path in files.items()
                    ],
                    request_timeout=300,
                )
        guest = _create(template, api_key, timeout)
        stack.callback(guest.kill)
        process = judge.commands.run(
            f'{_ROOT}/osworld/.venv/bin/python -u {_ROOT}/worker.py',
            cwd=folder,
            envs=env,
            background=True,
            stdin=True,
            timeout=timeout,
        )
        stack.callback(process.kill)
        connection = dict(
            id=guest.sandbox_id,
            token=guest.traffic_access_token,
            hosts={p: guest.get_host(p) for p in (5000, 9222, 8080)},
        )
        process.send_stdin(json.dumps(connection) + '\n')
        yield Desktop(judge, process, folder, directory)
