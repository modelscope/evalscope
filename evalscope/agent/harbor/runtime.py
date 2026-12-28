"""Harbor-specific construction, lifecycle and trajectory projection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from evalscope.agent.external.config import ExternalAgentConfig
from evalscope.api.agent import AgentTrace, AgentTraceEvent
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import InferenceResult
from evalscope.api.messages import ChatMessage
from evalscope.api.model import Model, ModelOutput
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner
from evalscope.utils.logger import get_logger

logger = get_logger()


class TrialOptions(BaseModel):
    """Resolved settings for one benchmark. Keep live objects out of Harbor serialization."""

    model_config = ConfigDict(frozen=True)
    task: Any = Field(exclude=True, repr=False)
    benchmark: str | None = None
    runner_config: ExternalAgentConfig | None = None
    environment_type: str
    environment_kwargs: dict
    agent_name: str
    max_turns: int | None
    output_dir: Path
    timeout_multiplier: float
    agent_timeout_sec: float | None
    verifier_timeout_sec: float | None
    agent_timeout_multiplier: float | None
    verifier_timeout_multiplier: float | None


def run_trial(options: TrialOptions, model: Model, sample: Sample, llm_factory: Callable[..., Any]) -> InferenceResult:
    """Run one upstream trial without taking over its verifier or resource lifecycle."""
    from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TrialConfig, VerifierConfig
    from harbor.models.trial.config import TaskConfig as TrialTaskConfig
    from harbor.trial.trial import Trial

    env_kwargs = {k: v for k, v in options.environment_kwargs.items() if k != 'type'}
    environment_config = EnvironmentConfig(type=options.environment_type, **env_kwargs)

    agent_kwargs = {} if options.agent_name in ('codex', 'oracle') else {'max_turns': options.max_turns}
    if options.agent_name == 'terminus-2':
        agent_kwargs.update(
            {
                'parser_name': 'json',
                'enable_summarize': True,
                'proactive_summarization_threshold': 8000,
                'collect_rollout_details': False,
            }
        )

    runner_config = options.runner_config
    model_name = options.task.model if options.task and isinstance(options.task.model, str) else model.name
    selection = {'name': options.agent_name}
    if runner_config:
        selection = {'import_path': 'evalscope.agent.harbor.runner:EvalScopeAgent'}
        agent_kwargs = {}
    agent_config = AgentConfig(
        **selection,
        model_name=model_name,
        override_timeout_sec=options.agent_timeout_sec,
        kwargs=agent_kwargs,
    )

    trial_task_config = TrialTaskConfig.model_validate(sample.metadata)
    trial_config = TrialConfig(
        task=trial_task_config,
        trials_dir=Path(options.output_dir) / 'trials',
        agent=agent_config,
        verifier=VerifierConfig(override_timeout_sec=options.verifier_timeout_sec),
        environment=environment_config,
        timeout_multiplier=options.timeout_multiplier,
        agent_timeout_multiplier=options.agent_timeout_multiplier,
        verifier_timeout_multiplier=options.verifier_timeout_multiplier,
    )

    harbor_llm = llm_factory(model=model) if options.agent_name == 'terminus-2' else None

    async def run() -> tuple[Any, InferenceResult | None, tuple[AgentTraceEvent, ...]]:
        trial = await Trial.create(trial_config)
        if harbor_llm is not None:
            # Harbor 0.31 accepts backend names only. Keep this integration seam here.
            if not hasattr(trial.agent, '_llm'):
                raise RuntimeError('Incompatible Harbor Terminus-2 LLM adapter')
            trial.agent._llm = harbor_llm
        if runner_config:
            trial.agent.bind(options.task, model, sample, options.environment_type, options.benchmark)
        result = await trial.run()
        if runner_config:
            return result, trial.agent.evidence, trial.agent.partial_events
        return result, None, ()

    result, evidence, partial = AsyncioLoopRunner.run(run())
    result_dict = result.model_dump(mode='json')
    sample.metadata['result'] = result_dict
    output = ModelOutput.from_content(model=model_name, content=result_dict.get('trial_uri', ''))
    if evidence is not None:
        return InferenceResult(output=output, trace=evidence.trace, messages=evidence.messages)
    trace, messages = load_harbor_trace(
        options.environment_type, result_dict, harbor_llm.perf_metrics if harbor_llm else None
    )
    if not trace and result_dict.get('exception_info'):
        from evalscope.api.agent.trace import failed_trace

        error = result_dict['exception_info'].get('exception_type') or 'TrialError'
        strategy = (
            options.task.execution_route(options.benchmark).route if runner_config and options.benchmark else 'harbor'
        )
        trace = failed_trace(options.agent_name, options.environment_type, error, strategy=strategy, partial=partial)
    return InferenceResult(output=output, trace=trace, messages=messages)


def load_harbor_trace(
    environment: str,
    result_dict: dict,
    perf_metrics: Optional[List[Any]] = None,
) -> Tuple[Optional[AgentTrace], Optional[List[ChatMessage]]]:
    """Project upstream ATIF into the existing sample review schema."""
    trial_uri = result_dict.get('trial_uri') or ''
    from evalscope.trace.atif import project_atif, read_atif, trial_trajectory

    if not trial_uri.startswith('file://'):
        return None, None
    trajectory_path = trial_trajectory(Path(trial_uri[7:]) / 'agent')
    if not trajectory_path:
        return None, None
    try:
        records = read_atif(trajectory_path)
        if len(records) == 1:
            return project_atif(records[0], environment=environment, perf_metrics=perf_metrics)
    except Exception as exc:
        logger.warning(f'Unable to read Harbor trajectory ({type(exc).__name__})')
    return None, None
