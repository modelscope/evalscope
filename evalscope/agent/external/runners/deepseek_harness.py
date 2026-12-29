"""Runner for DeepSeek Harness's ``dsh`` headless profile."""

import json
import shlex
import shutil
import tempfile
import uuid
from typing import Any, Dict, List, Optional

from evalscope.api.agent import AgentEnvironment
from evalscope.api.registry import register_runner
from evalscope.utils.logger import get_logger

from .base import AgentRunner, AgentRunResult, BridgeEndpoint, ExternalAgentTask, RunnerTimeoutError
from .evidence import dsh_events
from .install_helper import ensure_node_via_apt, install_npm_cli, install_task_skills, node_present

logger = get_logger()


def _supports_dsh_node(version: str) -> bool:
    """Return whether ``version`` is supported by the pinned DSH release."""
    try:
        major, minor, *_ = (int(part) for part in version.split('.'))
    except ValueError:
        return False
    return major >= 24 or (major == 22 and minor >= 19)


@register_runner('deepseek-harness')
class DeepSeekHarnessRunner(AgentRunner):
    """Drive ``dsh --profile headless`` for one sample."""

    direct_protocol = 'openai_api'
    framework: str = 'deepseek-harness'
    _INSTALL_TIMEOUT_S: float = 300.0
    _DEFAULT_DSH_VERSION: str = '0.1.5-rc.2'

    def __init__(
        self,
        *,
        model_name: str = '',
        extra_args: Optional[List[str]] = None,
        auto_install: bool = True,
        dsh_version: str = _DEFAULT_DSH_VERSION,
        permission_mode: str = 'danger-full-access',
        install_timeout_s: float = _INSTALL_TIMEOUT_S,
        home_override: Optional[str] = None,
        node_setup_url: str = 'https://deb.nodesource.com/setup_22.x',
        **_: Any,
    ) -> None:
        self._model_name = model_name
        self._extra_args = list(extra_args or [])
        self._auto_install = auto_install
        self._dsh_version = dsh_version
        self._permission_mode = permission_mode
        self._install_timeout_s = install_timeout_s
        self._home_override = home_override
        self._node_setup_url = node_setup_url
        self._bin_dir: str | None = None

    async def setup(self, env: AgentEnvironment) -> None:
        """Ensure DeepSeek Harness is installed inside the environment."""
        if await self._dsh_present(env):
            return
        if not self._auto_install:
            raise RuntimeError(
                'dsh CLI not found in the agent environment and auto_install=False. '
                'Either use evalscope/agent/external/dockerfiles/Dockerfile.deepseek-harness '
                'or pass auto_install=True.'
            )
        if getattr(env, 'name', None) in ('enclave', 'e2b', 'docker'):
            if not await node_present(env):
                await ensure_node_via_apt(
                    env,
                    node_setup_url=self._node_setup_url,
                    timeout_s=self._install_timeout_s,
                    runner_name='DeepSeekHarnessRunner',
                    version_checker=_supports_dsh_node,
                )
            # Use an isolated dependency tree: global npm installs can leave Cordis plugins unresolved.
            prefix = f'/tmp/evalscope-dsh-{uuid.uuid4().hex}'
            install = await env.exec(
                [
                    'npm',
                    'install',
                    '--prefix',
                    prefix,
                    '--no-fund',
                    '--no-audit',
                    'node@22',
                    f'@deepseek-ai/dsh@{self._dsh_version}',
                ],
                timeout=self._install_timeout_s,
            )
            if install.timed_out:
                raise TimeoutError(f'DSH isolated installation timed out after {self._install_timeout_s}s.')
            if install.returncode:
                from evalscope.api.agent.trace import redact

                detail = redact((install.stderr or install.stdout or '').strip())[-500:]
                raise RuntimeError(f'DSH isolated Node.js installation failed (rc={install.returncode}): {detail}')
            self._bin_dir = f'{prefix}/node_modules/.bin'
            probe = await env.exec(self._command(['dsh', '--help']))
            if probe.returncode:
                raise RuntimeError('Isolated dsh --help failed.')
            return
        await self._install_dsh(env)
        if not await self._dsh_present(env):
            raise RuntimeError(
                'dsh install reported success but `dsh --help` still fails. '
                'Inspect the install logs above for the underlying cause.'
            )

    def _command(self, argv: list[str]) -> list[str]:
        if not self._bin_dir:
            return argv
        return ['bash', '-c', f'PATH={self._bin_dir}:$PATH exec "$@"', 'bash', *argv]

    async def _dsh_present(self, env: AgentEnvironment) -> bool:
        probe = await env.exec(['bash', '-c', 'command -v dsh && dsh --help'])
        if probe.returncode == 0:
            logger.debug(f'deepseek-harness probe: {probe.stdout.strip()!r}')
            return True
        return False

    async def _install_dsh(self, env: AgentEnvironment) -> None:
        """Install the pinned DSH npm package."""
        await ensure_node_via_apt(
            env,
            node_setup_url=self._node_setup_url,
            timeout_s=self._install_timeout_s,
            runner_name='DeepSeekHarnessRunner',
            version_checker=_supports_dsh_node,
        )
        await install_npm_cli(
            env, f'@deepseek-ai/dsh@{self._dsh_version}', self._install_timeout_s, type(self).__name__
        )

    async def run(
        self,
        task: ExternalAgentTask,
        env: AgentEnvironment,
        bridge: BridgeEndpoint,
    ) -> AgentRunResult:
        home_dir = self._resolve_home()
        owns_home_dir = home_dir is not None and self._home_override is None
        env_vars: Dict[str, str] = {
            'OPENAI_API_KEY': bridge.trial_token,
            'DSH_PERMISSION_MODE': self._permission_mode,
        }
        if home_dir is not None:
            env_vars['DSH_HOME'] = home_dir
            env_vars['HOME'] = home_dir

        try:
            await install_task_skills(
                env,
                task,
                home_dir=home_dir,
                native_install_paths=[f'{home_dir}/skills'] if home_dir else [],
                runner_name='DeepSeekHarnessRunner',
            )
            await self._write_settings(env, env_vars, bridge)
            cmd = ['dsh', '--profile', 'headless']
            cmd.extend(self._extra_args)
            cmd.extend(['--', task.instruction])

            sample_id = (task.metadata or {}).get('sample_id')
            env_name = getattr(env, 'name', type(env).__name__)
            logger.info(
                f'deepseek-harness launching: sample={sample_id} env={env_name} '
                f'model={self._model_name or "default"} '
                f'timeout={task.timeout}s instruction_chars={len(task.instruction)}'
            )
            result = await env.exec(self._command(cmd), timeout=task.timeout, env=env_vars)
            logger.info(
                f'deepseek-harness exited: sample={sample_id} rc={result.returncode} '
                f'wall={result.duration:.1f}s '
                f'stdout={len(result.stdout or "")}B stderr={len(result.stderr or "")}B '
                f'timed_out={result.timed_out}'
            )
            events = []
            if bridge.direct and owns_home_dir:
                try:
                    log = await env.exec(self._command(['node', '-e', _SESSION_READER, home_dir]), timeout=20)
                    if not log.returncode:
                        events = dsh_events(log.stdout)
                except Exception as exc:
                    logger.warning(f'Unable to collect DSH session ({type(exc).__name__})')
                if not events:
                    logger.warning('No structured DSH session events available.')
            if result.timed_out:
                error = RunnerTimeoutError(
                    f'deepseek-harness timed out after {task.timeout}s (returncode={result.returncode})'
                )
                error.trace_events = tuple(events)
                raise error
            if result.returncode != 0:
                tail_stderr = (result.stderr or '').strip()[-2000:]
                tail_stdout = (result.stdout or '').strip()[-2000:]
                error = RuntimeError(
                    f'deepseek-harness exited with code {result.returncode}: {tail_stderr or tail_stdout}'
                )
                error.trace_events = tuple(events)
                raise error
            return AgentRunResult(
                events=events,
                output=result.stdout.strip(),
                final_answer=result.stdout.strip() if bridge.direct else '',
                metrics={'wall_time': result.duration, 'returncode': result.returncode},
            )
        finally:
            if owns_home_dir and home_dir:
                shutil.rmtree(home_dir, ignore_errors=True)

    async def _write_settings(
        self,
        env: AgentEnvironment,
        env_vars: Dict[str, str],
        bridge: BridgeEndpoint,
    ) -> None:
        settings = {
            'llm-pi-ai': {
                'providers': {
                    'evalscope-bridge': {
                        'apiKeyEnv': 'OPENAI_API_KEY',
                        'api': 'openai-completions',
                        'baseURL': bridge.base_url if bridge.direct else f'{bridge.base_url}/openai/v1',
                        'compat': {
                            'supportsDeveloperRole': False,
                            'maxTokensField': 'max_tokens',
                        },
                        'models': [{'id': self._model_name or 'default'}],
                    }
                }
            },
            'agent-default-model': {
                'provider': 'evalscope-bridge',
                'model': self._model_name or 'default',
            },
        }
        content = shlex.quote(json.dumps(settings))
        # A title request can finish before the real task and pollute both the trace and token counts.
        # Only change the isolated profile we own, never a user-supplied home.
        patch = ''
        if self._home_override is None and 'DSH_HOME' in env_vars:
            patch = ' && echo "[{id: session-title-llm, disabled: true}]" > "$settings_dir/cordis.patch.yml"'
        write = await env.exec(
            [
                'bash',
                '-c',
                f'settings_dir="${{DSH_HOME:-$HOME/.dsh}}"; mkdir -p "$settings_dir"; '
                f'printf %s {content} > "$settings_dir/settings.yaml"{patch}',
            ],
            timeout=10,
            env=env_vars,
        )
        if write.returncode != 0:
            raise RuntimeError(
                f'DeepSeekHarnessRunner: failed to write DSH settings (rc={write.returncode}). '
                f'stderr={write.stderr.strip()[-1000:]!r}'
            )

    def _resolve_home(self) -> Optional[str]:
        """Pick the DSH_HOME value for the subprocess."""
        if self._home_override == '':
            return None
        if self._home_override is not None:
            return self._home_override
        return tempfile.mkdtemp(prefix='evalscope-dsh-')


# DSH uses a persisted headless session, compressed by default. Only read the
# fresh per-task home and return an allowlist of fields, never provider streams.
_SESSION_READER = r"""
const fs = require('node:fs'), path = require('node:path'), z = require('node:zlib');
const base = path.join(process.argv[1], 'sessions');
function scan(dir, depth) {
  if (depth > 4) return;
  for (const entry of fs.readdirSync(dir,{withFileTypes:true})) {
    const file=path.join(dir,entry.name);
    if (entry.isDirectory()) scan(file,depth+1);
    if (!entry.isFile() || !/^session(?:\.v\d+)?\.jsonl(?:\.zstd)?$/.test(entry.name)) continue;
    if (fs.statSync(file).size > 16777216) continue;
    let bytes=fs.readFileSync(file);
    // DSH appends independent checksummed frames. Node 22's sync decoder
    // returns only the first frame (the session header) for concatenated input.
    if (file.endsWith('.zstd')) {
      const magic = Buffer.from([0x28,0xb5,0x2f,0xfd]), frames=[];
      let remaining=67108864, offset=0;
      while (offset < bytes.length) {
        if (frames.length >= 16384 || remaining <= 0) throw Error('Session exceeds limits');
        const next=bytes.indexOf(magic,offset+4);
        const end=next<0 ? bytes.length : next;
        const frame=z.zstdDecompressSync(bytes.subarray(offset,end),{maxOutputLength:remaining});
        frames.push(frame);
        remaining-=frame.length;
        offset=end;
      }
      bytes=Buffer.concat(frames);
    }
    for (const line of bytes.toString().split('\n')) {
      if (!line.trim()) continue;
      const {type,data:d}=JSON.parse(line);
      if (!d) continue;
      let out;
      if (type==='assistant/message') {
        const blocks = d.message?.content;
        const text = Array.isArray(blocks) ? blocks.filter(b=>b?.type==='text' && typeof b.text==='string')
          .map(b=>b.text).join('\n') : typeof blocks==='string' ? blocks : '';
        out={turn:d.turn,step:d.step,text,input_tokens:d.usage?.inputTokens,output_tokens:d.usage?.outputTokens};
      }
      if (type==='tool/call') {
        out={name:d.name,id:d.callId,turn:d.turn,step:d.step};
        // Session v1 records the original JSON string, including malformed tool input.
        let args=d.arguments;
        if (typeof args==='string') {
          try { args=JSON.parse(args); } catch { args=null; }
        }
        if (typeof args?.command==='string') {
          out.command=args.command.slice(0,65536);
          out.truncated=args.command.length>65536;
        } else {
          for (const key of ['path','file_path','filePath']) {
            if (typeof args?.[key]==='string') out.arguments={[key]:args[key].slice(0,4096)};
          }
        }
      }
      if (type==='tool/result') {
        const blocks=d.message?.content;
        const parts=[];
        for (const b of Array.isArray(blocks) ? blocks : []) {
          const value=b.content ?? b.output ?? b.text;
          if (typeof value==='string') parts.push(value);
          if (Array.isArray(value)) for (const v of value) {
            if (v?.type==='text' && typeof v.text==='string') parts.push(v.text);
          }
        }
        const text=parts.join('\n');
        out={id:d.message?.source?.callId,is_error:blocks?.[0]?.isError,
             output:parts.length ? text.slice(0,65536) : undefined,truncated:text.length>65536};
      }
      if (out) console.log(JSON.stringify({type,...out}));
    }
  }
}
scan(base,0);
"""
