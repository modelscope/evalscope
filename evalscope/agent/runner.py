"""Native agent loop runner.

Drives a sample through the native AgentLoop stack — strategy / tools /
environment resolution + :func:`run_agent_loop` invocation — so that
:meth:`DefaultDataAdapter._on_agent_inference` reduces to a one-line
delegate that mirrors :func:`run_external_agent`.

This module is orchestration-only.  Adapter-specific hooks
(``build_sandbox_config``, final-answer extraction) are passed in as
callables so the adapter remains the single source of truth for
per-benchmark overrides.
"""

from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

from evalscope.agent.skills import (
    DEFAULT_SKILLS_INSTALL_DIR,
    format_skills_prompt,
    install_agent_skills,
    resolve_agent_skills,
)
from evalscope.agent.tools.bash import apply_bash_command_timeout_defaults
from evalscope.api.agent import AgentEnvironment, AgentLoopResult, prepare_environment, run_agent_loop
from evalscope.api.evaluator import InferenceResult
from evalscope.api.messages import ChatMessageUser
from evalscope.api.model import Model
from evalscope.api.registry import get_environment, get_strategy, resolve_tool_infos, resolve_tools
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner
from evalscope.utils.logger import get_logger

if TYPE_CHECKING:
    from evalscope.api.dataset import Sample
    from evalscope.config import TaskConfig

logger = get_logger()


def run_native_agent(
    *,
    task_config: 'TaskConfig',
    model: Model,
    sample: 'Sample',
    build_sandbox_config: Callable[['Sample'], Optional[Dict[str, Any]]],
    extract_final_answer: Callable[[AgentLoopResult, Any], str],
    environment_override: Optional[AgentEnvironment] = None,
) -> InferenceResult:
    """Drive a sample through the native AgentLoop and return its result.

    Mirrors the shape of :func:`run_external_agent`: returns an
    :class:`InferenceResult` bundling the final ``ModelOutput`` with the
    loop's full message trail and structured :class:`AgentTrace`.

    Args:
        task_config: Carries both ``agent_config`` (strategy / tools / env)
            and ``sandbox`` (engine / default_config / manager_config).
        model: Driving :class:`Model`.
        sample: Sample being processed.
        build_sandbox_config: Adapter hook returning a per-sample sandbox
            config dict; merged on top of
            ``task_config.sandbox.default_config``.  May return ``None``.
        extract_final_answer: Adapter hook returning the final prediction
            string from the completed loop result.  Receives the loop
            result and the strategy instance.
    """
    cfg = task_config.agent_config
    strategy_cls = get_strategy(cfg.strategy)
    strategy = strategy_cls(**cfg.kwargs)

    handlers = resolve_tools(cfg.tools)

    # Resolve ToolInfo schemas from the registry so the model can see them.
    registered_tool_infos = resolve_tool_infos(cfg.tools)

    environment = environment_override
    if environment is None:
        environment = build_native_environment(task_config, sample, build_sandbox_config)
    owns_environment = environment_override is None

    if isinstance(sample.input, list):
        initial_messages = list(sample.input)
    else:
        initial_messages = [ChatMessageUser(content=sample.input)]
    skills = resolve_agent_skills(
        sample_metadata=sample.metadata,
        config_skills_dir=cfg.skills_dir,
        prompt_base_dir=DEFAULT_SKILLS_INSTALL_DIR,
        install_paths=[DEFAULT_SKILLS_INSTALL_DIR],
    )
    if cfg.skill_prompt_nudge and skills.enabled:
        nudge = format_skills_prompt(skills.skills)
        if nudge:
            initial_messages.insert(0, ChatMessageUser(content=nudge))

    # Complete local setup before allocating external resources.
    sample_tools = list(sample.tools or [])
    all_tools = sample_tools + [t for t in registered_tool_infos if t not in sample_tools]
    handlers, all_tools = apply_bash_command_timeout_defaults(handlers, all_tools, cfg.command_timeout)

    prepare_environment(environment, sample_id=sample.id, close_on_failure=owns_environment)

    if environment is not None:
        try:
            AsyncioLoopRunner.run(install_agent_skills(environment, skills, runner_name='NativeAgentRunner'))
        except Exception:
            if owns_environment:
                AsyncioLoopRunner.run(environment.close())
            raise

    result: AgentLoopResult = run_agent_loop(
        model=model,
        strategy=strategy,
        handlers=handlers,
        environment=environment,
        initial_messages=initial_messages,
        all_tools=all_tools,
        max_steps=cfg.max_steps,
        sample_id=sample.id,
        trace_strategy_name=cfg.strategy,
        trace_env_name=getattr(environment, 'engine', None) or getattr(environment, 'name', cfg.environment),
        mcp_configs=list(cfg.mcp_servers) or None,
        close_environment=owns_environment,
        validate_tool_arguments=cfg.validate_tool_arguments,
    )

    final_text = extract_final_answer(result, strategy)
    output = result.final_output
    output.completion = final_text  # normalise content via existing setter
    return InferenceResult(output=output, messages=result.messages, trace=result.trace)


def native_environment_name(task_config: 'TaskConfig') -> Optional[str]:
    """Resolve native execution independently of a separate grading sandbox."""
    agent = task_config.agent_config
    sandbox = task_config.sandbox
    selected = sandbox.engine if sandbox and sandbox.enabled else None
    name = agent.environment or selected
    if name not in ('enclave', 'docker', 'e2b', 'volcengine'):
        return name
    return agent.environment_extra.get('engine') or selected or ('docker' if name == 'enclave' else name)


def build_native_environment(
    task_config: 'TaskConfig',
    sample: 'Sample',
    build_sandbox_config: Callable[['Sample'], Optional[Dict[str, Any]]],
) -> Optional[AgentEnvironment]:
    """Build the native environment from task settings and sample overrides.

    Precedence (lowest -> highest):
      1. ``task_config.sandbox`` — engine / default_config / manager_config
         carried alongside the pooled CodeExecutionSandboxMixin so sandbox settings are
         defined **once** at the task level.
      2. ``build_sandbox_config(sample)`` — per-sample override hook.
      3. ``agent_config.command_timeout`` — default timeout for command-style environments.
      4. ``agent_config.environment_extra`` — raw kwargs forwarded verbatim
         to the environment constructor (last word for power users).
    """
    sandbox = task_config.sandbox
    name = native_environment_name(task_config)
    if name is None:
        return None
    env_kwargs: Dict[str, Any] = {}
    base_sandbox_cfg: Dict[str, Any] = {}

    if sandbox is not None and sandbox.enabled and name != 'local':
        env_kwargs['engine'] = sandbox.engine
        base_sandbox_cfg = dict(sandbox.default_config or {})
        if sandbox.manager_config:
            env_kwargs['manager_config'] = dict(sandbox.manager_config)

    try:
        per_sample_cfg = build_sandbox_config(sample) or {}
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning(f'build_sandbox_config raised {exc!r}; falling back to task-level sandbox config.')
        per_sample_cfg = {}

    merged_sandbox_cfg: Dict[str, Any] = {**base_sandbox_cfg, **per_sample_cfg}
    if merged_sandbox_cfg:
        env_kwargs['sandbox_config'] = merged_sandbox_cfg

    if task_config.agent_config.command_timeout is not None:
        env_kwargs['timeout'] = task_config.agent_config.command_timeout

    # environment_extra wins over everything above.
    env_kwargs.update(task_config.agent_config.environment_extra)
    if name in ('docker', 'e2b', 'volcengine'):
        env_kwargs.setdefault('engine', name)
    return get_environment(task_config.agent_config.environment or name)(**env_kwargs)
