"""Glue between :class:`DefaultDataAdapter` and the bridge / runner stack.

The adapter layer is intentionally a single function (no wrapper class) so
that the branch added to ``DefaultDataAdapter._on_inference`` stays narrow
and compatible benchmarks can use the same runner.

``AgentLoopAdapter`` benchmarks (e.g. SWE-bench Pro) reach the same entry
point but pass an ``environment_override`` produced by their per-sample
``build_environment(sample)``, plus a ``post_run_hook`` that recovers the
benchmark's prediction artifact (e.g. ``git diff``) from the sandbox
before it is closed.
"""

import platform
import time
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Dict, Optional

from evalscope.agent.skills import (
    DEFAULT_SKILLS_INSTALL_DIR,
    ResolvedSkills,
    format_skills_prompt,
    resolve_agent_skills,
)
from evalscope.api.agent import AgentEnvironment, AgentTrace
from evalscope.api.evaluator import InferenceResult
from evalscope.api.messages import ChatMessageAssistant, ChatMessageSystem, ChatMessageUser
from evalscope.api.model import Model, ModelOutput
from evalscope.api.model.model_output import ChatCompletionChoice
from evalscope.api.registry import get_environment
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner
from evalscope.utils.logger import get_logger

from .bridge import ModelProxyServer
from .bridge.server import DOCKER_ENV_NAMES
from .config import ExternalAgentConfig
from .runners import AgentRunner, AgentRunResult, ExternalAgentTask, RunnerTimeoutError, get_runner

if TYPE_CHECKING:
    from evalscope.api.dataset import Sample
    from evalscope.config import TaskConfig

logger = get_logger()

#: Type alias for the optional post-run extraction hook. Receives the
#: still-open environment, the runner result, and the sample; returns the
#: prediction string used for ``InferenceResult.output``.
PostRunHook = Callable[[AgentEnvironment, AgentRunResult, 'Sample'], Awaitable[str]]


def build_runner(config: ExternalAgentConfig, model: str) -> AgentRunner:
    """Construct the selected CLI for both standalone and Harbor workspaces."""
    return get_runner(config.framework)(**{'model_name': model, **config.kwargs})


def prepare_instruction(config: ExternalAgentConfig, sample: 'Sample', instruction: str) -> tuple[str, ResolvedSkills]:
    """Resolve task skills identically for all workspace owners."""
    for msg in sample.input if isinstance(sample.input, list) else ():
        content = getattr(msg, 'content', None)
        if isinstance(content, list) and any(getattr(part, 'type', None) != 'text' for part in content):
            raise ValueError('External CLI execution requires a text prompt or explicitly staged attachments.')
    skills = resolve_agent_skills(
        sample_metadata=sample.metadata,
        config_skills_dir=config.skills_dir,
        prompt_base_dir=DEFAULT_SKILLS_INSTALL_DIR,
        install_paths=[DEFAULT_SKILLS_INSTALL_DIR],
    )
    if config.skill_prompt_nudge and skills.enabled:
        nudge = format_skills_prompt(skills.skills)
        if nudge:
            instruction = f'{nudge}\n\n{instruction}'
    return instruction, skills


def run_external_agent(
    config: ExternalAgentConfig,
    model: Model,
    sample: 'Sample',
    *,
    task_config: Optional['TaskConfig'] = None,
    benchmark: str | None = None,
    environment_override: Optional[AgentEnvironment] = None,
    instruction_override: Optional[str] = None,
    post_run_hook: Optional[PostRunHook] = None,
    close_environment: bool = True,
) -> InferenceResult:
    """Synchronously drive one sample through an external agent runner.

    Returns an :class:`InferenceResult` whose ``output`` text is the
    agent's final stdout (or ``post_run_hook`` return value when set),
    ``messages`` is the bridge-reconstructed transcript, and ``trace``
    is the shared :class:`AgentTrace` (same shape as native AgentLoop
    runs, distinguished by ``framework``).

    Parameters
    ----------
    environment_override:
        Pre-built :class:`AgentEnvironment` from the caller. When set,
        ``config.environment`` / ``config.environment_extra`` are ignored
        — used by :class:`AgentLoopAdapter` benchmarks that need a
        per-sample sandbox (e.g. SWE-bench Pro's per-instance image).
    instruction_override:
        Replaces the default ``sample.input``-derived instruction. Used
        by adapters with a richer per-sample template (e.g. SWE-bench
        Pro's ``INSTANCE_TEMPLATE``).
    post_run_hook:
        Optional ``async (env, run_result, sample) -> str`` callback
        invoked inside the environment context, before close. Its return
        value replaces ``run_result.output`` as the InferenceResult text
        — the typical use is ``extract_patch(env, cwd)`` for SWE-bench
        adapters that recover a ``git diff`` from the working tree.
    close_environment:
        Whether this function owns and closes the environment. Set to
        ``False`` when passing a caller-owned ``environment_override`` that
        must remain open after the external runner finishes.

    Uses :class:`AsyncioLoopRunner` to submit the coroutine to the calling
    thread's long-lived background loop.  That loop is reused across
    samples so the :class:`ModelProxyServer` singleton (which binds to it)
    only spins up once per worker thread instead of once per sample.
    """
    if environment_override is None and not close_environment:
        raise ValueError('close_environment=False requires environment_override')

    instruction = instruction_override if instruction_override is not None else _instruction_from_sample(sample)
    instruction, skills = prepare_instruction(config, sample, instruction)
    return AsyncioLoopRunner.run(
        run_external_agent_async(
            config=config,
            model=model,
            sample=sample,
            instruction=instruction,
            skills=skills,
            environment_override=environment_override,
            post_run_hook=post_run_hook,
            close_environment=close_environment,
            task_config=task_config,
            benchmark=benchmark,
        )
    )


async def run_external_agent_async(
    config: ExternalAgentConfig,
    model: Model,
    sample: 'Sample',
    instruction: str,
    skills: ResolvedSkills,
    environment_override: Optional[AgentEnvironment],
    post_run_hook: Optional[PostRunHook],
    close_environment: bool,
    task_config: Optional['TaskConfig'] = None,
    prepared_runner: Any = None,
    benchmark: str | None = None,
) -> InferenceResult:
    """Run a configured CLI with either an owned or a borrowed workspace."""
    from .routing import resolve_route

    route = None
    if task_config is not None:
        route = task_config.execution_route(benchmark) if benchmark else resolve_route(task_config)
        if config is not task_config.agent_config and config != task_config.agent_config:
            raise ValueError('Runner and task configurations differ.')
    if config.route == 'direct' and route is None:
        raise ValueError('Direct CLI execution requires task_config.')

    if environment_override is not None:
        env: AgentEnvironment = environment_override
    else:
        options = dict(config.environment_extra)
        name = config.environment
        if task_config and task_config.sandbox and task_config.sandbox.enabled and route.engine != 'local':
            sandbox = task_config.sandbox
            name = route.engine
            options.update(
                engine=name,
                manager_config=sandbox.manager_config or options.get('manager_config', {}),
                sandbox_config={**sandbox.default_config, **options.get('sandbox_config', {})},
            )
        if not name:
            raise ValueError('External agents require sandbox.enabled or an explicit agent environment.')
        if name in ('docker', 'e2b', 'volcengine'):
            options.setdefault('engine', name)
        if name == 'e2b':
            sandbox_options = options.get('sandbox_config', {})
            if not (sandbox_options.get('image') or sandbox_options.get('template')):
                options['sandbox_config'] = {**sandbox_options, 'template': 'base'}
        env = get_environment(name)(**options)

    actual = getattr(env, 'engine', None) or getattr(env, 'name', None)
    if route and actual in ('docker', 'e2b', 'local', 'volcengine', 'modal', 'daytona') and route.engine != actual:
        if close_environment:
            await env.close()
        raise ValueError(f'Requested workspace {route.engine}, got {actual}. Refusing to run {config.framework}.')
    direct = route is not None and route.route == 'direct'
    model_name = task_config.model if direct else getattr(model, 'name', '') or ''
    runner = prepared_runner or build_runner(config, model_name)
    request = ExternalAgentTask(
        instruction=instruction,
        timeout=config.timeout,
        metadata={'sample_id': getattr(sample, 'id', None), 'agent_skills': skills.model_dump()},
    )
    if direct:
        from .direct import run_direct

        try:
            if prepared_runner is None:
                await env.prepare()
                await runner.setup(env)
            result, inference = await run_direct(task_config, request, env, runner)
            if post_run_hook is not None:
                output = await post_run_hook(env, result, sample)
                inference.output = _to_model_output(output, model_name=task_config.model)
            return inference
        finally:
            if close_environment:
                await env.close()

    # Resolve env *before* starting the bridge so a dockerized env can
    # force the bind to 0.0.0.0 — otherwise the bridge would listen on
    # 127.0.0.1 inside the host and the agent inside the container would
    # see "connection refused" with no useful diagnostic.
    env_name = getattr(env, 'name', '') or ''
    remote = route and route.public_bridge
    is_docker_env = not remote and (actual == 'docker' or env_name in DOCKER_ENV_NAMES)
    proxy_host = '0.0.0.0' if is_docker_env else config.bridge.proxy_host

    if prepared_runner is None and is_docker_env and platform.system() == 'Linux':
        _maybe_inject_host_gateway(env)

    proxy = await ModelProxyServer.get_or_start(
        host='127.0.0.1' if remote else proxy_host,
        port=route.port if remote else config.bridge.proxy_port,
    )

    async with proxy.trial_session(model=model, framework=config.framework) as session:
        messages = []

        async def run_in_environment() -> str:
            nonlocal messages
            session.recorder.record_run_start(
                framework=config.framework,
                cmd_summary=type(runner).__name__,
            )
            run_started = time.monotonic()
            run_error: Optional[str] = None
            run_returncode = -1
            run_timed_out = False
            try:
                if prepared_runner is None:
                    await runner.setup(env)
                endpoint = session.endpoint_view(for_env=env)
                if remote:
                    endpoint.base_url = remote
                    probe = await env.exec(
                        [
                            'sh',
                            '-c',
                            'curl -fsS --max-time 8 -H "Authorization: Bearer $TRIAL_TOKEN" "$TRIAL_URL/trial-ready"',
                        ],
                        timeout=10,
                        env={'TRIAL_TOKEN': endpoint.trial_token, 'TRIAL_URL': remote},
                    )
                    if probe.returncode or probe.stdout.strip() != 'evalscope-trial-ready':
                        raise RuntimeError('E2B cannot reach the current Bridge session. Check routing and curl.')
                result = await runner.run(
                    task=request,
                    env=env,
                    bridge=endpoint,
                )
                messages = session.recorder.messages()
                result.final_answer = next(
                    (
                        message.text
                        for message in reversed(messages)
                        if isinstance(message, ChatMessageAssistant) and message.text
                    ),
                    '',
                )
                run_returncode = int(result.metrics.get('returncode', 0))
            except Exception as exc:
                run_error = type(exc).__name__
                run_timed_out = isinstance(exc, RunnerTimeoutError)
                exc.trace_events = tuple(
                    e
                    for e in session.recorder.snapshot().events
                    if e.type.value in ('tool_call', 'tool_result', 'model_generate')
                )
                raise
            finally:
                session.recorder.record_run_end(
                    returncode=run_returncode,
                    timed_out=run_timed_out,
                    wall_time=time.monotonic() - run_started,
                    error=run_error,
                )

            # Run the post-run hook inside the env context so adapters can
            # still query the sandbox (e.g. extract a ``git diff``) before
            # the per-sample environment is closed.
            if post_run_hook is not None:
                return await post_run_hook(env, result, sample)
            return result.output

        if close_environment:
            async with env:
                final_text = await run_in_environment()
        else:
            final_text = await run_in_environment()

        trace: AgentTrace = session.recorder.snapshot()
        # Prefer the env's own ``name`` (set on the AgentEnvironment subclass)
        # over ``config.environment`` so AgentLoopAdapter-driven runs
        # (where the env comes from ``build_environment(sample)`` and
        # ``config.environment`` is ``None``) still record a meaningful
        # source on the trace.
        trace.environment = route.engine if route and route.engine else actual or config.environment
        trace.strategy = 'bridge'

        # For external agents without a post_run_hook, prefer the last
        # assistant message captured by the bridge (clean model text) over
        # the raw runner stdout which may contain protocol-level noise
        # (e.g. opencode's JSON stream events).  The bridge intercepts
        # every LLM response through the proxy, so ``messages`` always
        # holds the authoritative transcript.
        if post_run_hook is None and messages:
            for msg in reversed(messages):
                if isinstance(msg, ChatMessageAssistant) and msg.text:
                    final_text = msg.text
                    break

    output = _to_model_output(final_text, model_name=getattr(model, 'name', '') or '')
    return InferenceResult(output=output, messages=messages, trace=trace)


def _maybe_inject_host_gateway(env: AgentEnvironment) -> None:
    """On Linux, register ``host.docker.internal:host-gateway`` as an
    extra host entry so the agent inside the container can resolve back
    to the bridge running on the host (Docker Desktop on macOS / Windows
    provides the alias natively).
    """
    merge = getattr(env, 'merge_sandbox_config', None)
    if not callable(merge):
        # Custom env without the overlay hook — can't know whether the
        # underlying engine supports extra_hosts at all.
        logger.debug(f'_maybe_inject_host_gateway: env {type(env).__name__} has no merge_sandbox_config hook')
        return
    try:
        merge({'extra_hosts': {'host.docker.internal': 'host-gateway'}})
    except RuntimeError as exc:
        # Sandbox already started — caller ordering bug, warn loudly.
        logger.warning(f'_maybe_inject_host_gateway: sandbox already running, host-gateway not injected ({exc})')


def _instruction_from_sample(sample: 'Sample') -> str:
    """Render the sample input as a single instruction string."""
    inp = sample.input
    if isinstance(inp, str):
        return inp
    parts = []
    for msg in inp or []:
        if isinstance(msg, (ChatMessageSystem, ChatMessageUser)):
            parts.append(msg.text)
        else:
            parts.append(getattr(msg, 'text', '') or '')
    return '\n\n'.join(p for p in parts if p)


def _to_model_output(text: str, *, model_name: str) -> ModelOutput:
    """Wrap the agent's final answer in a single-choice ModelOutput."""
    choice = ChatCompletionChoice.from_content(text)
    meta: Dict[str, Any] = {'source': 'agent.external'}
    return ModelOutput(model=model_name, choices=[choice], metadata=meta)
